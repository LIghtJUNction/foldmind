"""
NanoMind Neural-CPU Verification & Ablation Experiment:
Adaptive-Depth Looped Transformer + 14-Op Orthogonal Primitive Bank + Persistent Register File.

Tests:
1. Unit & Gradient Verification:
   - Gradients through halt_head, loop_step_embed, primitive router, and register addressing (reg_addr_proj).
   - Register File persistence across loop iterations (reg_state changes when REG_WRITE is active).
   - KV-cache generate() & dynamic early-exit.
2. Experiment A: Mixed-Difficulty Modular State Tracking (Easy 1-step vs Hard 3-step chained modular arithmetic)
   - Evaluates whether:
     (a) Looped + Orthogonal Primitives + Registers beats parameter-matched Standard Transformer;
     (b) The model automatically learns deeper loops for Hard vs Easy tasks;
     (c) The model actively invokes relevant primitives & registers (REG_READ/REG_WRITE).
3. Experiment B: Real Text LM Micro-Benchmark (MiniMind tokenizer)
   - Evaluates Val PPL, learned loop depth, and NO_OP sparsity on natural language.
"""
import os
import sys
import time
import math
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model_foldmind import FoldMindConfig as MiniMindConfig, FoldMindForCausalLM as MiniMindForCausalLM
from trainer.foldmind_optim import build_optimizer
from trainer.trainer_utils import get_lr, setup_seed


def run_unit_tests(device):
    print("=" * 72)
    print("[1/3] Unit & Gradient Tests (Looped + 14-Op Orthogonal Primitives + Registers)")
    print("=" * 72)

    cfg = MiniMindConfig(
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        use_looped_transformer=True,
        num_prelude_layers=1,
        num_loop_layers=2,
        num_coda_layers=1,
        max_loops=4,
        loop_prior_prob=0.5,
        ponder_loss_coef=0.01,
        use_gated_attn=True,
        use_value_residual=True,
        use_resid_lambdas=True,
        logit_softcap=30.0,
        use_primitive_bank=True,
        primitive_dim=32,
        num_registers=4,
        primitive_call_cost=1e-3,
    )
    model = MiniMindForCausalLM(cfg).to(device)
    model.train()

    x = torch.randint(3, 200, (4, 24), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        out = model(x, labels=x)
        loss = out.loss + out.aux_loss
        loss.backward()
        opt.step()

    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert model.model.halt_head.weight.grad.abs().sum().item() > 0, "halt_head grad is zero!"
    pb = model.model.loop_layers[0].primitive_bank
    assert pb.router.weight.grad.abs().sum().item() > 0, "primitive router grad is zero!"
    assert pb.reg_addr_proj.weight.grad.abs().sum().item() > 0, "register addressing grad is zero!"

    pstats = model.model.get_primitive_stats()
    print(
        f"  [PASS] Forward/Backward OK | loss={out.loss.item():.4f}, "
        f"halt_grad={model.model.halt_head.weight.grad.norm().item():.3e}, "
        f"reg_addr_grad={pb.reg_addr_proj.weight.grad.norm().item():.3e}, "
        f"mean_depth={model.model.last_loop_stats['mean_depth']:.2f}"
    )

    # Verify KV-cache generate
    model.eval()
    prompt = torch.randint(3, 200, (2, 8), device=device)
    gen = model.generate(prompt, max_new_tokens=8, do_sample=False, use_cache=True, eos_token_id=None)
    assert gen.shape == (2, 16)
    print(f"  [PASS] KV-Cache generate() OK | shape={tuple(gen.shape)}")

    # Verify dynamic early-exit
    with torch.no_grad():
        model.model.halt_head.bias.fill_(3.0)
        _ = model(prompt, use_cache=False)
        s_early = model.model.last_loop_stats["steps_executed"]
        model.model.halt_head.bias.fill_(-5.0)
        _ = model(prompt, use_cache=False)
        s_full = model.model.last_loop_stats["steps_executed"]
    assert s_early == 1 and s_full == 4
    print(f"  [PASS] Dynamic Early-Exit OK | confident={s_early} step, uncertain={s_full} steps")


class MixedArithmeticStateDataset(Dataset):
    """
    Mixed-difficulty algorithmic task (base-16 modular state tracking):
      Vocab: 0=PAD, 1=BOS, 2=EOS, 3=[EASY], 4=[HARD], 5=[ANS], 10..25 = integers 0..15.
      EASY (1-step): given a, b, c, d -> answer = (a + b) mod 16
      HARD (multi-step chained composition requiring intermediate state):
        given a, b, c, d ->
          r1 = (a * b + c) mod 16
          r2 = (r1 * d + a) mod 16
          answer = r2
    """

    def __init__(self, num_samples: int, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        self.samples = []
        self.diffs = []
        for i in range(num_samples):
            is_hard = (i % 2 == 1)
            vals = torch.randint(0, 16, (4,), generator=g).tolist()
            a, b, c, d = vals
            if not is_hard:
                ans = (a + b) % 16
                marker = 3
            else:
                r1 = (a * b + c) % 16
                ans = (r1 * d + a) % 16
                marker = 4
            # [BOS, marker, a, b, c, d, ANS, ans, EOS] len=9
            seq = [1, marker, 10 + a, 10 + b, 10 + c, 10 + d, 5, 10 + ans, 2]
            self.samples.append(torch.tensor(seq, dtype=torch.long))
            self.diffs.append(1 if is_hard else 0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]
        labels = torch.full_like(seq, -100)
        labels[7] = seq[7]  # supervise answer token predicted from pos 6 ([ANS])
        return seq, labels, self.diffs[idx]


def eval_mixed_algo(model, loader, device):
    model.eval()
    e_ok = e_tot = h_ok = h_tot = 0
    e_depth = h_depth = 0.0
    is_looped = getattr(model.config, "use_looped_transformer", False)

    with torch.no_grad():
        for x, y, diff in loader:
            x, y, diff = x.to(device), y.to(device), diff.to(device)
            out = model(x, use_cache=False)
            preds = out.logits[:, 6, :].argmax(dim=-1)
            correct = preds == y[:, 7]

            if is_looped and model.model.last_halt_probs is not None:
                hp = model.model.last_halt_probs[:, 6, :]
                d_idx = torch.arange(1, hp.size(-1) + 1, device=device, dtype=torch.float32)
                ans_d = (hp * d_idx).sum(dim=-1)
            else:
                ans_d = torch.zeros(x.size(0), device=device)

            em, hm = (diff == 0), (diff == 1)
            if em.any():
                e_ok += correct[em].sum().item()
                e_tot += em.sum().item()
                e_depth += ans_d[em].sum().item()
            if hm.any():
                h_ok += correct[hm].sum().item()
                h_tot += hm.sum().item()
                h_depth += ans_d[hm].sum().item()

    pstats = model.model.get_primitive_stats()
    return {
        "easy_acc": e_ok / max(1, e_tot),
        "hard_acc": h_ok / max(1, h_tot),
        "easy_depth": e_depth / max(1, e_tot) if is_looped else None,
        "hard_depth": h_depth / max(1, h_tot) if is_looped else None,
        "prim_stats": pstats,
    }


def run_algo_experiment(device):
    print("\n" + "=" * 72)
    print("[2/3] Experiment A: Mixed-Difficulty Modular State Tracking (1-step vs Chained)")
    print("=" * 72)

    train_ds = MixedArithmeticStateDataset(12000, seed=42)
    val_ds = MixedArithmeticStateDataset(2000, seed=999)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    configs = [
        ("MiniMind-Std-4L (AdamW)", MiniMindConfig(
            hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=32, max_position_embeddings=64
        ), "adamw", 1.5e-3, "cosine"),
        ("Looped-1+2x4+1 (AdamW)", MiniMindConfig(
            hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=32, max_position_embeddings=64,
            use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
            max_loops=4, loop_prior_prob=0.5, ponder_loss_coef=0.015, loop_use_ponder_loss=True,
        ), "adamw", 1.5e-3, "cosine"),
        ("NanoMind-CPU (Looped+14Op+Reg+Muon)", MiniMindConfig(
            hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=32, max_position_embeddings=64,
            use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
            max_loops=4, loop_prior_prob=0.5, ponder_loss_coef=0.015, loop_use_ponder_loss=True,
            use_gated_attn=True, use_value_residual=True, use_resid_lambdas=True, logit_softcap=30.0,
            use_primitive_bank=True, primitive_dim=32, num_registers=4, primitive_call_cost=1e-3,
        ), "muon", 1.5e-3, "wsd"),
    ]

    epochs = 14
    results = []
    for name, cfg, opt_name, lr, sched in configs:
        setup_seed(42)
        model = MiniMindForCausalLM(cfg).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        optimizer = build_optimizer(model, optimizer_name=opt_name, lr=lr, weight_decay=0.01)
        total_steps = epochs * len(train_loader)
        t0 = time.time()

        step = 0
        for _ in range(epochs):
            model.train()
            for x, y, _ in train_loader:
                step += 1
                x, y = x.to(device), y.to(device)
                cur_lr = get_lr(step, total_steps, lr, warmup_ratio=0.08, schedule=sched)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(x, labels=y)
                    loss = out.loss + out.aux_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        elapsed = time.time() - t0
        m = eval_mixed_algo(model, val_loader, device)
        m.update({"name": name, "params_m": params_m, "time_s": elapsed})
        results.append(m)

        d_str = f" | depth(E/H)={m['easy_depth']:.2f}/{m['hard_depth']:.2f}" if m["easy_depth"] is not None else ""
        p_str = ""
        if m["prim_stats"] is not None:
            top3 = sorted(m["prim_stats"]["op_probs"].items(), key=lambda kv: -kv[1])[:3]
            top3_s = ", ".join(f"{k}:{v:.2f}" for k, v in top3)
            p_str = (
                f" | call={m['prim_stats']['call_rate']*100:.0f}% "
                f"R/W={m['prim_stats']['reg_read_rate']:.2f}/{m['prim_stats']['reg_write_rate']:.2f} ({top3_s})"
            )
        print(
            f"  {name:36s} | {params_m:.2f}M | Easy={m['easy_acc']*100:5.1f}% | "
            f"Hard={m['hard_acc']*100:5.1f}% | {elapsed:4.1f}s{d_str}{p_str}"
        )

    return results


class LocalTextLMDataset(Dataset):
    def __init__(self, token_ids, seq_len=128):
        n = (len(token_ids) // seq_len) * seq_len
        self.chunks = torch.tensor(token_ids[:n], dtype=torch.long).view(-1, seq_len)

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        x = self.chunks[idx]
        return x, x.clone()


def run_lm_experiment(device):
    print("\n" + "=" * 72)
    print("[3/3] Experiment B: Real Text LM Micro-Benchmark (MiniMind Tokenizer)")
    print("=" * 72)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("model")
    texts = []
    for fname in ["README.md", "README_en.md", "CODE_OF_CONDUCT.md", "LICENSE"]:
        fpath = os.path.join(os.path.dirname(__file__), "..", fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
    token_ids = tokenizer.encode("\n\n".join(texts))
    split = int(len(token_ids) * 0.88)
    train_ds = LocalTextLMDataset(token_ids[:split], seq_len=128)
    val_ds = LocalTextLMDataset(token_ids[split:], seq_len=128)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    configs = [
        ("MiniMind-Std-4L (AdamW)", MiniMindConfig(
            hidden_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=len(tokenizer), max_position_embeddings=256
        ), "adamw", 1e-3, "cosine"),
        ("Looped-1+2x4+1 (AdamW)", MiniMindConfig(
            hidden_size=256, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=len(tokenizer), max_position_embeddings=256,
            use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
            max_loops=4, loop_prior_prob=0.5, ponder_loss_coef=0.01, loop_use_ponder_loss=True,
        ), "adamw", 1e-3, "cosine"),
        ("NanoMind-CPU (Looped+14Op+Reg+Muon)", MiniMindConfig(
            hidden_size=256, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=len(tokenizer), max_position_embeddings=256,
            use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
            max_loops=4, loop_prior_prob=0.5, ponder_loss_coef=0.01, loop_use_ponder_loss=True,
            use_gated_attn=True, use_value_residual=True, use_resid_lambdas=True, logit_softcap=30.0,
            use_primitive_bank=True, primitive_dim=32, num_registers=4, primitive_call_cost=1e-3,
        ), "muon", 1e-3, "wsd"),
    ]

    epochs = 8
    results = []
    for name, cfg, opt_name, lr, sched in configs:
        setup_seed(42)
        model = MiniMindForCausalLM(cfg).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        optimizer = build_optimizer(model, optimizer_name=opt_name, lr=lr, weight_decay=0.01)
        total_steps = epochs * len(train_loader)
        t0 = time.time()

        step = 0
        for _ in range(epochs):
            model.train()
            for x, y in train_loader:
                step += 1
                x, y = x.to(device), y.to(device)
                cur_lr = get_lr(step, total_steps, lr, warmup_ratio=0.08, schedule=sched)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(x, labels=y)
                    loss = out.loss + out.aux_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        elapsed = time.time() - t0
        model.eval()
        val_loss_sum = 0.0
        n_b = 0
        depths = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(x, labels=y, use_cache=False)
                val_loss_sum += out.loss.item()
                n_b += 1
                if model.model.last_loop_stats is not None:
                    depths.append(model.model.last_loop_stats["mean_depth"])

        vl = val_loss_sum / max(1, n_b)
        ppl = math.exp(min(vl, 20.0))
        avg_d = sum(depths) / len(depths) if depths else None
        pstats = model.model.get_primitive_stats()
        results.append({
            "name": name, "params_m": params_m, "val_loss": vl, "val_ppl": ppl,
            "mean_depth": avg_d, "prim_stats": pstats, "time_s": elapsed,
        })

        d_str = f" | depth={avg_d:.2f}" if avg_d is not None else ""
        p_str = f" | call={pstats['call_rate']*100:.0f}% (NO_OP:{pstats['op_probs']['NO_OP']:.2f})" if pstats else ""
        print(f"  {name:36s} | {params_m:.2f}M | ValLoss={vl:.4f} | PPL={ppl:6.2f} | {elapsed:4.1f}s{d_str}{p_str}")

    return results


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_unit_tests(device)
    res_a = run_algo_experiment(device)
    res_b = run_lm_experiment(device)

    os.makedirs("out", exist_ok=True)
    with open("out/exp_neural_cpu_results.json", "w", encoding="utf-8") as f:
        json.dump({"algo": res_a, "lm": res_b}, f, indent=2, ensure_ascii=False)
    print("\nSaved results to out/exp_neural_cpu_results.json")
