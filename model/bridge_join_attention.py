"""
Bridge-Key Join 2-Simplicial Attention (Causal Inverted-Index Sparse Ternary Attention).

Instead of selecting a flat pool of candidate tokens and taking their full Cartesian product
(O((r*b)^2) pairs), each layer maintains a causal inverted index over M learnable bridge keys:
  - Token t registers into top-k_w bridge keys via two distinct projections:
      g_L(x_t) -> Left-evidence posting lists  L[m]
      g_R(x_t) -> Right-evidence posting lists R[m]
  - Query i selects top-r bridge keys via g_Q(x_i), fetches up to b causal left tokens from L[m]
    and up to b causal right tokens from R[m] per key m, forms ONLY within-key pairs L[m] x R[m]
    (at most r * b^2 pairs instead of (r * b)^2), deduplicates the union, and runs ONE joint
    softmax over all deduplicated pairs.

Training first version via Teacher Distillation:
  A short-sequence exact Global Causal 2-Simplicial Teacher provides target pair distribution
  P*[i, j, k]. The bridge routers learn to co-bucket high-weight pairs via:
      p_join(i, j, k) = sum_m pi_Q(m|i) * pi_L(m|j) * pi_R(m|k)
      L_route = -sum_{i,j,k} P*[i,j,k] * log(p_join(i,j,k) + eps) + lambda_bal * L_balance
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BridgeKeyRouter(nn.Module):
    """
    Per-head learnable bridge-key routers (Query, Left-evidence, Right-evidence)
    for causal inverted-index Join retrieval.
    """

    def __init__(self, hidden_size: int, n_heads: int, num_buckets: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.num_buckets = num_buckets
        self.q_route = nn.Linear(hidden_size, n_heads * num_buckets, bias=True)
        self.l_route = nn.Linear(hidden_size, n_heads * num_buckets, bias=True)
        self.r_route = nn.Linear(hidden_size, n_heads * num_buckets, bias=True)

    def forward(self, x: torch.Tensor):
        # x: [B, S, H_dim] -> logits [B, H, S, M]
        bsz, seq_len, _ = x.shape
        gq = self.q_route(x).view(bsz, seq_len, self.n_heads, self.num_buckets).transpose(1, 2)
        gl = self.l_route(x).view(bsz, seq_len, self.n_heads, self.num_buckets).transpose(1, 2)
        gr = self.r_route(x).view(bsz, seq_len, self.n_heads, self.num_buckets).transpose(1, 2)
        return gq, gl, gr

    def distillation_loss(
        self,
        x: torch.Tensor,
        teacher_probs: torch.Tensor,
        query_mask: torch.Tensor = None,
        balance_coef: float = 0.05,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Distill (q_route, l_route, r_route) from exact Global 2-Simplicial teacher_probs P*[B, H, S, S, S].
        p_join[b, h, i, j, k] = sum_m pi_Q[b,h,i,m] * pi_L[b,h,j,m] * pi_R[b,h,k,m].
        """
        gq, gl, gr = self.forward(x)
        pi_q = F.softmax(gq.float() / temperature, dim=-1)  # [B, H, S, M]
        pi_l = F.softmax(gl.float() / temperature, dim=-1)
        pi_r = F.softmax(gr.float() / temperature, dim=-1)

        # Co-bucketing probability via factored einsum: [B, H, S, S, S]
        p_join = torch.einsum("bhim,bhjm,bhkm->bhijk", pi_q, pi_l, pi_r).clamp(min=1e-8)

        # Weighted negative log-likelihood of teacher's high-weight evidence pairs co-bucketing
        nll = -(teacher_probs.detach().float() * torch.log(p_join)).sum(dim=(-2, -1))  # [B, H, S]
        if query_mask is not None:
            qm = query_mask.float()[:, None, :]  # [B, 1, S]
            route_loss = (nll * qm).sum() / qm.sum().clamp(min=1.0)
        else:
            route_loss = nll.mean()

        # Load-balancing diversity penalty across buckets (prevents collapsing to 1 bucket)
        M = float(self.num_buckets)
        bal = 0.0
        for pi in (pi_q, pi_l, pi_r):
            mean_p = pi.mean(dim=(0, 2))  # [H, M]
            # Minimize sum(mean_p^2) * M (minimum = 1.0 when uniform)
            bal = bal + (mean_p.pow(2).sum(dim=-1) * M).mean()
        bal = bal / 3.0

        return route_loss + balance_coef * bal


@torch.no_grad()
def bridge_join_retrieve_and_attend(
    q: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    gq: torch.Tensor,
    gl: torch.Tensor,
    gr: torch.Tensor,
    query_pos: int,
    r_keys: int = 4,
    b_per_side: int = 2,
    k_write: int = 2,
):
    """
    Inference-only Causal Inverted-Index Bridge-Key Join for a single query position `query_pos`.
    - Each causal token t <= query_pos writes into its top `k_write` Left buckets and top `k_write` Right buckets.
    - Query selects top `r_keys` bridge keys.
    - From each selected key m, retrieves up to `b_per_side` causal left tokens and `b_per_side` causal right tokens
      (ranked by bucket routing score).
    - Forms ONLY within-key pairs (j, k) in L[m] x R[m] (<= r_keys * b_per_side^2 pairs),
      deduplicates the union, computes exact 2-Simplicial scores, and runs ONE joint softmax.

    Returns:
      out: [B, H, D]
      retrieved_pair_sets: list[list[set[tuple[int, int]]]] of shape [B][H]
    """
    bsz, n_heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    max_pos = query_pos + 1
    out = torch.zeros((bsz, n_heads, head_dim), device=q.device, dtype=q.dtype)
    retrieved_sets = [[set() for _ in range(n_heads)] for _ in range(bsz)]

    # Precompute routing probabilities on causal prefix [0..query_pos]
    pq = F.softmax(gq[:, :, query_pos, :].float(), dim=-1)       # [B, H, M]
    pl = F.softmax(gl[:, :, :max_pos, :].float(), dim=-1)        # [B, H, P, M]
    pr = F.softmax(gr[:, :, :max_pos, :].float(), dim=-1)        # [B, H, P, M]

    top_q_keys = torch.topk(pq, k=min(r_keys, pq.size(-1)), dim=-1).indices  # [B, H, r]
    # Top k_write buckets per token for Left and Right inverted indexes
    l_write_idx = torch.topk(pl, k=min(k_write, pl.size(-1)), dim=-1).indices  # [B, H, P, kw]
    r_write_idx = torch.topk(pr, k=min(k_write, pr.size(-1)), dim=-1).indices  # [B, H, P, kw]

    for bi in range(bsz):
        for hi in range(n_heads):
            # Build causal inverted index for this (bi, hi)
            left_lists = {}
            right_lists = {}
            lw = l_write_idx[bi, hi].tolist()
            rw = r_write_idx[bi, hi].tolist()
            pl_bh = pl[bi, hi]
            pr_bh = pr[bi, hi]
            for t in range(max_pos):
                for m in lw[t]:
                    left_lists.setdefault(m, []).append((float(pl_bh[t, m].item()), t))
                for m in rw[t]:
                    right_lists.setdefault(m, []).append((float(pr_bh[t, m].item()), t))

            # Join within each selected bridge key and deduplicate
            pairs = set()
            for m in top_q_keys[bi, hi].tolist():
                l_cands = left_lists.get(m, [])
                r_cands = right_lists.get(m, [])
                if not l_cands or not r_cands:
                    continue
                # Keep top b_per_side per side by bucket affinity
                l_top = [t for _, t in sorted(l_cands, reverse=True)[:b_per_side]]
                r_top = [t for _, t in sorted(r_cands, reverse=True)[:b_per_side]]
                for j in l_top:
                    for k in r_top:
                        pairs.add((j, k))

            retrieved_sets[bi][hi] = pairs
            if not pairs:
                continue

            pair_list = list(pairs)
            j_idx = torch.tensor([p[0] for p in pair_list], device=q.device, dtype=torch.long)
            k_idx = torch.tensor([p[1] for p in pair_list], device=q.device, dtype=torch.long)

            qi = q[bi, hi, query_pos].float()     # [D]
            aj = a[bi, hi, j_idx].float()         # [P_cnt, D]
            bk = b[bi, hi, k_idx].float()         # [P_cnt, D]
            uj = u[bi, hi, j_idx].float()         # [P_cnt, D]
            vk = v[bi, hi, k_idx].float()         # [P_cnt, D]

            scores = ((qi.unsqueeze(0) * aj * bk).sum(dim=-1)) * scale  # [P_cnt]
            probs = F.softmax(scores, dim=-1)
            out[bi, hi] = (probs.unsqueeze(-1) * (uj * vk)).sum(dim=0).to(q.dtype)

    return out, retrieved_sets


@torch.no_grad()
def topk_cartesian_retrieve_and_attend(
    q: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    query_pos: int,
    k_per_side: int = 4,
):
    """
    Baseline Top-K Cartesian Retrieval under the SAME pair budget (k_per_side^2 <= r * b^2):
    Selects top-K left tokens by bilinear dot(q[i], a[j]) and top-K right tokens by dot(q[i], b[k]),
    forms their Cartesian product L_topK x R_topK, and runs ONE joint 2-Simplicial softmax.
    """
    bsz, n_heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    max_pos = query_pos + 1
    k_eff = min(k_per_side, max_pos)
    out = torch.zeros((bsz, n_heads, head_dim), device=q.device, dtype=q.dtype)
    retrieved_sets = [[set() for _ in range(n_heads)] for _ in range(bsz)]

    qi_all = q[:, :, query_pos, :].float()          # [B, H, D]
    sl = torch.einsum("bhd,bhjd->bhj", qi_all, a[:, :, :max_pos, :].float())
    sr = torch.einsum("bhd,bhkd->bhk", qi_all, b[:, :, :max_pos, :].float())
    top_l = torch.topk(sl, k=k_eff, dim=-1).indices  # [B, H, K]
    top_r = torch.topk(sr, k=k_eff, dim=-1).indices  # [B, H, K]

    for bi in range(bsz):
        for hi in range(n_heads):
            l_list = top_l[bi, hi].tolist()
            r_list = top_r[bi, hi].tolist()
            pairs = [(j, k) for j in l_list for k in r_list]
            retrieved_sets[bi][hi] = set(pairs)

            j_idx = torch.tensor([p[0] for p in pairs], device=q.device, dtype=torch.long)
            k_idx = torch.tensor([p[1] for p in pairs], device=q.device, dtype=torch.long)

            qi = q[bi, hi, query_pos].float()
            aj = a[bi, hi, j_idx].float()
            bk = b[bi, hi, k_idx].float()
            uj = u[bi, hi, j_idx].float()
            vk = v[bi, hi, k_idx].float()

            scores = ((qi.unsqueeze(0) * aj * bk).sum(dim=-1)) * scale
            probs = F.softmax(scores, dim=-1)
            out[bi, hi] = (probs.unsqueeze(-1) * (uj * vk)).sum(dim=0).to(q.dtype)

    return out, retrieved_sets
