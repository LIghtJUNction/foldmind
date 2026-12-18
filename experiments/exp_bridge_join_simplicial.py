"""
Matched-Budget Recall & Accuracy Experiment:
Bridge-Key Join 2-Simplicial Attention vs Top-K Cartesian Retrieval.

Task (Distant Relational Join — literally the user's "A组" bridge-key example):
  Each sequence (length L=21, 441 ordered pairs/query) contains:
    - 6 Left facts:   (role=LEFT,  bridge_key=g, val=v_L)   e.g. "李俊(v_L) 属于 组g"
    - 6 Right facts:  (role=RIGHT, bridge_key=g, val=v_R)   e.g. "组g 拥有 权限(v_R)"
    - 8 Distractors:  (role=NOISE, ...)
    - 1 Query at end: (role=QUERY, bridge_key=g*, ...)      e.g. "求 组g* 的联合属性 (v_L + v_R) mod 8"
  All 20 context tokens are randomly shuffled so the matching LEFT(g*) and RIGHT(g*)
  are arbitrarily far apart! Neither fact alone determines the answer.

Pipeline:
  1. Train an exact Global Causal 2-Simplicial Teacher until it solves the task (>95% Val Acc)
     and concentrates P*[i, j*, k*] onto the exact distant evidence pair (j*, k*).
  2. Distill BridgeKeyRouter (g_Q, g_L, g_R) from the frozen teacher's exact P*[i, j, k].
  3. At inference, compare Bridge-Key Join vs Top-K Cartesian under IDENTICAL pair budgets
     (<=4, <=9, <=16 pairs out of 441 total pairs):
       - Ground-Truth Evidence-Pair Recall: did the retrieved set contain (j*, k*)?
       - Teacher Attention Mass Recall: sum_{(j,k) in P_retrieved} P*[i, j, k]
       - End-to-End Sparse Inference Accuracy (using ONLY the sparse index!)
"""
import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.bridge_join_attention import (
    BridgeKeyRouter,
    bridge_join_retrieve_and_attend,
    topk_cartesian_retrieve_and_attend,
)
from trainer.trainer_utils import setup_seed


class DistantBridgeJoinDataset(Dataset):
    def __init__(self, num_samples: int, n_groups: int = 6, n_noise: int = 8, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        self.triples = []
        self.labels = []
        self.gt_pairs = []

        for _ in range(num_samples):
            # Assign random left & right values (0..7) to each of the n_groups bridge keys
            left_vals = torch.randint(0, 8, (n_groups,), generator=g).tolist()
            right_vals = torch.randint(0, 8, (n_groups,), generator=g).tolist()

            # Build context tokens: (role, bridge_key, value)
            # role: 0=LEFT, 1=RIGHT, 2=NOISE, 3=QUERY
            ctx = []
            for grp in range(n_groups):
                ctx.append((0, grp, left_vals[grp]))
                ctx.append((1, grp, right_vals[grp]))
            for _ in range(n_noise):
                nk = int(torch.randint(n_groups, n_groups + 4, (1,), generator=g).item())
                nv = int(torch.randint(0, 8, (1,), generator=g).item())
                ctx.append((2, nk, nv))

            perm = torch.randperm(len(ctx), generator=g).tolist()
            shuffled = [ctx[idx] for idx in perm]

            target_g = int(torch.randint(0, n_groups, (1,), generator=g).item())
            ans = (left_vals[target_g] + right_vals[target_g]) % 8

            j_star = next(pos for pos, tok in enumerate(shuffled) if tok[0] == 0 and tok[1] == target_g)
            k_star = next(pos for pos, tok in enumerate(shuffled) if tok[0] == 1 and tok[1] == target_g)

            seq = shuffled + [(3, target_g, 8)]  # query at final pos
            self.triples.append(torch.tensor(seq, dtype=torch.long))
            self.labels.append(ans)
            self.gt_pairs.append((j_star, k_star))

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        return self.triples[idx], self.labels[idx], self.gt_pairs[idx][0], self.gt_pairs[idx][1]


class GlobalSimplicialTeacher(nn.Module):
    def __init__(self, hidden_size=128, n_heads=4, num_classes=8):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.role_emb = nn.Embedding(4, hidden_size)
        self.key_emb = nn.Embedding(16, hidden_size)
        self.val_emb = nn.Embedding(16, hidden_size)
        self.pos_emb = nn.Embedding(32, hidden_size)
        self.in_mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 2), nn.SiLU(), nn.Linear(hidden_size * 2, hidden_size))

        self.norm1 = nn.RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.a_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.b_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.u_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.a_norm = nn.RMSNorm(self.head_dim)
        self.b_norm = nn.RMSNorm(self.head_dim)
        self.norm2 = nn.RMSNorm(hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 2), nn.SiLU(), nn.Linear(hidden_size * 2, hidden_size))
        self.cls_head = nn.Linear(hidden_size, num_classes)

    def forward(self, triples, return_probs=False):
        B, S, _ = triples.shape
        pos = torch.arange(S, device=triples.device).unsqueeze(0)
        x = (
            self.role_emb(triples[..., 0])
            + self.key_emb(triples[..., 1])
            + self.val_emb(triples[..., 2])
            + self.pos_emb(pos)
        )
        x = x + self.in_mlp(x)

        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).view(B, S, self.n_heads, self.head_dim)).transpose(1, 2)
        a = self.a_norm(self.a_proj(h).view(B, S, self.n_heads, self.head_dim)).transpose(1, 2)
        b = self.b_norm(self.b_proj(h).view(B, S, self.n_heads, self.head_dim)).transpose(1, 2)
        u = self.u_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.einsum("bhid,bhjd,bhkd->bhijk", q.float(), a.float(), b.float()) * scale
        idx = torch.arange(S, device=x.device)
        valid_j = idx[None, :] <= idx[:, None]
        valid = (valid_j[:, :, None] & valid_j[:, None, :])[None, None, :, :, :]
        scores = scores.masked_fill(~valid, float("-inf"))
        probs = F.softmax(scores.reshape(B, self.n_heads, S, S * S), dim=-1).reshape(B, self.n_heads, S, S, S)

        uv = u.float()[:, :, :, None, :] * v.float()[:, :, None, :, :]
        attn_out = torch.einsum("bhijk,bhjkd->bhid", probs, uv).to(x.dtype)
        y = x + self.o_proj(attn_out.transpose(1, 2).reshape(B, S, -1))
        y = y + self.mlp(self.norm2(y))
        logits = self.cls_head(y[:, -1, :])
        if return_probs:
            return logits, x, h, q, a, b, u, v, probs
        return logits

    def finish_from_query_attn(self, x_query, attn_q_out):
        B = x_query.size(0)
        y = x_query + self.o_proj(attn_q_out.reshape(B, -1))
        y = y + self.mlp(self.norm2(y))
        return self.cls_head(y)


def main():
    setup_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_ds = DistantBridgeJoinDataset(8000, n_groups=6, n_noise=8, seed=42)
    val_ds = DistantBridgeJoinDataset(1000, n_groups=6, n_noise=8, seed=999)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    # 1. Train Global 2-Simplicial Teacher
    print("\n[1/3] Training Global Causal 2-Simplicial Teacher (L=21, 441 ordered pairs/query)...")
    teacher = GlobalSimplicialTeacher(hidden_size=128, n_heads=4).to(device)
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=3e-3, weight_decay=0.01)
    for ep in range(1, 21):
        teacher.train()
        for seq, y, _, _ in train_loader:
            seq, y = seq.to(device), y.to(device)
            opt_t.zero_grad()
            loss = F.cross_entropy(teacher(seq), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt_t.step()
    teacher.eval()
    t_ok = t_tot = 0
    gt_mass = 0.0
    with torch.no_grad():
        for seq, y, js, ks in val_loader:
            seq, y = seq.to(device), y.to(device)
            logits, _, _, _, _, _, _, _, probs = teacher(seq, return_probs=True)
            t_ok += (logits.argmax(-1) == y).sum().item()
            for bi in range(seq.size(0)):
                gt_mass += probs[bi, :, -1, int(js[bi]), int(ks[bi])].max().item()
            t_tot += y.size(0)
    print(f"  Global 2-Simplicial Teacher Val Acc = {t_ok / t_tot * 100:.1f}% | Avg Max-Head Mass on GT (j*,k*) = {gt_mass / t_tot * 100:.1f}%")

    # 2. Distill Bridge-Key Router from Teacher's P*[i, j, k]
    print("\n[2/3] Distilling Bridge-Key Router (M=12 buckets) from Teacher's exact P*[i,j,k]...")
    router = BridgeKeyRouter(hidden_size=128, n_heads=4, num_buckets=12).to(device)
    opt_r = torch.optim.AdamW(router.parameters(), lr=5e-3)
    for ep in range(1, 16):
        router.train()
        ep_loss = 0.0
        for seq, _, _, _ in train_loader:
            seq = seq.to(device)
            with torch.no_grad():
                _, _, h, _, _, _, _, _, probs = teacher(seq, return_probs=True)
            q_mask = torch.zeros(seq.size(0), seq.size(1), device=device)
            q_mask[:, -1] = 1.0
            opt_r.zero_grad()
            rloss = router.distillation_loss(h, probs, query_mask=q_mask, balance_coef=0.05)
            rloss.backward()
            opt_r.step()
            ep_loss += rloss.item()
        if ep in (1, 8, 15):
            print(f"  Router Distill Epoch {ep:2d}/15 | loss={ep_loss/len(train_loader):.4f}")

    # 3. Matched-Budget Comparison: Bridge-Key Join vs Top-K Cartesian
    print("\n[3/3] Matched-Budget Comparison (Bridge-Key Join vs Top-K Cartesian, out of 441 pairs)")
    print(f"  {'Pair Budget':20s} | {'Method':22s} | {'AvgPairs':>8s} | {'GT-Pair Recall':>14s} | {'Mass Recall':>11s} | {'Sparse Acc':>10s}")
    print("  " + "-" * 98)

    router.eval()
    budgets = [
        ("Budget <=  4 pairs", (1, 2, 1), 2),   # r=1, b=2 -> <=4 pairs vs K=2 -> 4 pairs
        ("Budget <=  9 pairs", (2, 2, 2), 3),   # r=2, b=2 -> <=8 pairs vs K=3 -> 9 pairs
        ("Budget <= 16 pairs", (4, 2, 2), 4),   # r=4, b=2 -> <=16 pairs vs K=4 -> 16 pairs
    ]

    for b_label, (r_k, b_s, kw), k_top in budgets:
        for mode in ("bridge", "topk"):
            gt_hits = 0
            mass_sum = 0.0
            pair_cnt_sum = 0
            acc_ok = 0
            total = 0

            with torch.no_grad():
                for seq, y, js, ks in val_loader:
                    seq, y = seq.to(device), y.to(device)
                    _, x, h, q, a, b_t, u, v, probs = teacher(seq, return_probs=True)
                    q_pos = seq.size(1) - 1

                    if mode == "bridge":
                        gq, gl, gr = router(h)
                        out_q, ret_sets = bridge_join_retrieve_and_attend(
                            q, a, b_t, u, v, gq, gl, gr, query_pos=q_pos, r_keys=r_k, b_per_side=b_s, k_write=kw
                        )
                    else:
                        out_q, ret_sets = topk_cartesian_retrieve_and_attend(
                            q, a, b_t, u, v, query_pos=q_pos, k_per_side=k_top
                        )

                    logits = teacher.finish_from_query_attn(x[:, q_pos, :], out_q)
                    acc_ok += (logits.argmax(-1) == y).sum().item()

                    p_q = probs[:, :, q_pos, :, :]
                    for bi in range(seq.size(0)):
                        gt_pair = (int(js[bi].item()), int(ks[bi].item()))
                        hit_any_head = False
                        for hi in range(teacher.n_heads):
                            pset = ret_sets[bi][hi]
                            pair_cnt_sum += len(pset)
                            if gt_pair in pset:
                                hit_any_head = True
                            if pset:
                                j_i = [p[0] for p in pset]
                                k_i = [p[1] for p in pset]
                                mass_sum += p_q[bi, hi, j_i, k_i].sum().item()
                        if hit_any_head:
                            gt_hits += 1
                    total += seq.size(0)

            avg_pairs = pair_cnt_sum / (total * teacher.n_heads)
            gt_rec = gt_hits / total * 100.0
            mass_rec = mass_sum / (total * teacher.n_heads) * 100.0
            acc = acc_ok / total * 100.0
            m_name = f"Bridge-Join (r={r_k},b={b_s})" if mode == "bridge" else f"Top-K Cart  (K={k_top})"
            print(f"  {b_label:20s} | {m_name:22s} | {avg_pairs:8.1f} | {gt_rec:13.1f}% | {mass_rec:10.1f}% | {acc:9.1f}%")
        print("  " + "-" * 98)


if __name__ == "__main__":
    main()
