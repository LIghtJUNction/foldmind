"""
Looped Transformer (Adaptive Recurrent Depth) Verification & Controlled Ablation Experiments.

Tests:
1. Unit & gradient verification (PonderNet halting gradient, KV-cache generate, early-exit, TTC scaling).
2. Experiment A: Mixed-Difficulty Algorithmic Task (Easy 1-hop vs Hard multi-hop modular state tracking)
   - Tests whether the model *automatically learns* to allocate deeper loops to harder inputs
     without any explicit depth supervision!
   - Compares Standard 4L vs Standard 8L vs Looped (4L params, up to 4 loops) vs NanoMind-Looped (Muon + GatedAttn + VRes).
3. Experiment B: Real Chinese/English LM Micro-Benchmark using MiniMind's tokenizer.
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
    print("=" * 70)
    print("[1/3] Running Unit & Gradient Verification Tests")
    print("=" * 70)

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
        primitive_call_cost=1e-3,
    )
    model = MiniMindForCausalLM(cfg).to(device)
    model.train()

    x = torch.randint(3, 200, (4, 32), device=device)
    out = model(x, labels=x)
    loss = out.loss + out.aux_loss
    loss.backward()

    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert model.model.halt_head.weight.grad is not None, "halt_head.weight has no gradient!"
    assert model.model.halt_head.weight.grad.abs().sum().item() > 0, "halt_head.weight grad is zero!"
    assert model.model.loop_step_embed.weight.grad.abs().sum().item() > 0, "loop_step_embed grad is zero!"
    prim_router_grad = model.model.loop_layers[0].primitive_bank.router.weight.grad
    assert prim_router_grad is not None and prim_router_grad.abs().sum().item() > 0, "primitive router grad is zero!"
    prim_stats = model.model.get_primitive_stats()
    print(f"  [PASS] Forward/Backward OK | loss={out.loss.item():.4f}, aux={out.aux_loss.item():.4f}, "
          f"halt_grad_norm={model.model.halt_head.weight.grad.norm().item():.4e}, "
          f"mean_depth={model.model.last_loop_stats['mean_depth']:.2f}, "
          f"prim_soft_call_rate={prim_stats['soft_call_rate']:.2f}")

    # Test KV-cache generate
    model.eval()
    prompt = torch.randint(3, 200, (2, 8), device=device)
    gen = model.generate(prompt, max_new_tokens=10, do_sample=False, use_cache=True, eos_token_id=None)
    assert gen.shape == (2, 18), f"Unexpected generate shape: {gen.shape}"
    print(f"  [PASS] KV-Cache generate() OK | output shape={tuple(gen.shape)}")

    # Test inference early-exit (use_cache=False)
    with torch.no_grad():
        model.model.halt_head.bias.fill_(3.0)  # high halt prob -> should exit at step 1
        _ = model(prompt, use_cache=False)
        early_steps = model.model.last_loop_stats["steps_executed"]
        assert early_steps == 1, f"Expected early exit at step 1, got {early_steps}"
        model.model.halt_head.bias.fill_(-5.0)  # low halt prob -> should run full max_loops
        _ = model(prompt, use_cache=False)
        full_steps = model.model.last_loop_stats["steps_executed"]
        assert full_steps == cfg.max_loops, f"Expected {cfg.max_loops} steps, got {full_steps}"
    print(f"  [PASS] Dynamic Early-Exit OK | high-confidence exit={early_steps} step, low-confidence={full_steps} steps")

    # Test Test-Time Compute (TTC) extrapolation beyond training max_loops
    with torch.no_grad():
        model.config.max_loops = 6
        out_ttc = model(prompt, use_cache=False)
        assert model.model.last_loop_stats["steps_executed"] == 6
    print(f"  [PASS] Test-Time Compute Extrapolation OK | trained max_loops=4 -> inferred at 6 loops")


class MixedDifficultyReasoningDataset(Dataset):
    """
    Synthetic mixed-difficulty reasoning dataset to test learned adaptive loop depth.
    Vocab:
      0: PAD, 1: BOS, 2: EOS
      3: [EASY] marker, 4: [HARD] marker, 5: [ANS] separator
      10..25: integers 0..15 (base-16 values)

    EASY task (solvable in 1 step):
      Given sequence x_0, x_1, ..., x_{L-1} -> answer is x_{L-1} (simple copy / 1-hop lookup).
    HARD task (requires multi-step latent composition):
      Given a permutation table P[0..7] and a start index s, compute 4-hop pointer chasing:
      P[P[P[P[s]]]]! (Each hop requires composing the lookup table one more time.)
    """

    def __init__(self, num_samples: int, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        self.samples = []
        self.difficulties = []  # 0 = easy, 1 = hard

        for i in range(num_samples):
            is_hard = (i % 2 == 1)
            # 8-element permutation over 0..7, encoded as tokens 10..17
            perm = torch.randperm(8, generator=g).tolist()
            start = int(torch.randint(0, 8, (1,), generator=g).item())
            if not is_hard:
                # 1-hop: P[start]
                ans = perm[start]
                marker = 3
            else:
                # 4-hop pointer chasing: P[P[P[P[start]]]]
                cur = start
                for _ in range(4):
                    cur = perm[cur]
                ans = cur
                marker = 4

            # Format: [BOS, marker, p0..p7, start, ANS, ans, EOS] -> fixed length 14
            seq = [1, marker] + [10 + v for v in perm] + [10 + start, 5, 10 + ans, 2]
            self.samples.append(torch.tensor(seq, dtype=torch.long))
            self.difficulties.append(1 if is_hard else 0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]
        # Only supervise the answer token (position 12, predicted from position 11 [ANS])
        labels = torch.full_like(seq, -100)
        labels[12] = seq[12]
        return seq, labels, self.difficulties[idx]


def evaluate_reasoning(model, loader, device):
    model.eval()
    easy_correct = easy_total = 0
    hard_correct = hard_total = 0
    easy_loss_sum = hard_loss_sum = 0.0
    easy_depth_sum = hard_depth_sum = 0.0
    is_looped = getattr(model.config, "use_looped_transformer", False)

    with torch.no_grad():
        for x, y, diff in loader:
            x, y, diff = x.to(device), y.to(device), diff.to(device)
            out = model(x, use_cache=False)
            # Predict position 12 from logits at position 11 ([ANS] token)
            ans_logits = out.logits[:, 11, :]
            ans_target = y[:, 12]
            preds = ans_logits.argmax(dim=-1)
            correct = (preds == ans_target)
            ce = F.cross_entropy(ans_logits, ans_target, reduction="none")

            if is_looped and model.model.last_halt_probs is not None:
                hp = model.model.last_halt_probs[:, 11, :]  # [B, T] at [ANS] token!
                depth_idx = torch.arange(1, hp.size(-1) + 1, device=device, dtype=torch.float32)
                ans_depths = (hp * depth_idx).sum(dim=-1)
            else:
                ans_depths = torch.zeros(x.size(0), device=device)

            easy_m = (diff == 0)
            hard_m = (diff == 1)
            if easy_m.any():
                easy_correct += correct[easy_m].sum().item()
                easy_total += easy_m.sum().item()
                easy_loss_sum += ce[easy_m].sum().item()
                easy_depth_sum += ans_depths[easy_m].sum().item()
            if hard_m.any():
                hard_correct += correct[hard_m].sum().item()
                hard_total += hard_m.sum().item()
                hard_loss_sum += ce[hard_m].sum().item()
                hard_depth_sum += ans_depths[hard_m].sum().item()

    return {
        "easy_acc": easy_correct / max(1, easy_total),
        "hard_acc": hard_correct / max(1, hard_total),
        "overall_acc": (easy_correct + hard_correct) / max(1, easy_total + hard_total),
        "easy_loss": easy_loss_sum / max(1, easy_total),
        "hard_loss": hard_loss_sum / max(1, hard_total),
        "easy_depth": easy_depth_sum / max(1, easy_total) if is_looped else None,
        "hard_depth": hard_depth_sum / max(1, hard_total) if is_looped else None,
    }


def run_reasoning_experiment(device):
    print("\n" + "=" * 70)
    print("[2/3] Experiment A: Mixed-Difficulty Pointer Chasing (1-hop Easy vs 4-hop Hard)")
    print("      Goal: Test parameter efficiency AND whether Looped Transformer learns")
    print("            deeper loops for Hard tasks vs shallower loops for Easy tasks!")
    print("=" * 70)

    train_ds = MixedDifficultyReasoningDataset(num_samples=16000, seed=42)
    val_ds = MixedDifficultyReasoningDataset(num_samples=2000, seed=999)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    configs = [
        ("Std-4L (AdamW)", MiniMindConfig(
            hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=32, max_position_embeddings=64
        ), "adamw", 1e-3, "cosine"),
        ("Std-8L (AdamW)", MiniMindConfig(
            hidden_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=32, max_position_embeddings=64
        ), "adamw", 1e-3, "cosine"),
        ("Looped-1+2x4+1 (AdamW)", MiniMindConfig(
            hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=32, max_position_embeddings=64,
            use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
            max_loops=4, loop_prior_prob=0.5, ponder_loss_coef=0.02, loop_use_ponder_loss=True,
        ), "adamw", 1e-3, "cosine"),
        ("NanoMind-Looped+PrimBank (Muon+WSD)", MiniMindConfig(
            hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=32, max_position_embeddings=64,
            use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
            max_loops=4, loop_prior_prob=0.5, ponder_loss_coef=0.02, loop_use_ponder_loss=True,
            use_gated_attn=True, use_value_residual=True, use_resid_lambdas=True, logit_softcap=30.0,
            use_primitive_bank=True, primitive_dim=32, primitive_call_cost=1e-3,
        ), "muon", 1e-3, "wsd"),
    ]

    epochs = 12
    results = []

    for name, cfg, opt_name, lr, sched in configs:
        setup_seed(42)
        model = MiniMindForCausalLM(cfg).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        optimizer = build_optimizer(model, optimizer_name=opt_name, lr=lr, weight_decay=0.01)
        total_steps = epochs * len(train_loader)
        t0 = time.time()

        step = 0
        for ep in range(epochs):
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
        metrics = evaluate_reasoning(model, val_loader, device)
        metrics["name"] = name
        metrics["params_m"] = params_m
        metrics["time_s"] = elapsed
        prim_stats = model.model.get_primitive_stats()
        if prim_stats is not None:
            metrics["prim_call_rate"] = prim_stats["call_rate"]
            metrics["prim_op_probs"] = prim_stats["op_probs"]
        results.append(metrics)

        depth_info = (
            f" | depth(Easy)={metrics['easy_depth']:.2f} vs depth(Hard)={metrics['hard_depth']:.2f}"
            if metrics["easy_depth"] is not None else ""
        )
        prim_info = f" | prim_call={prim_stats['call_rate']*100:.1f}%" if prim_stats is not None else ""
        print(
            f"  {name:38s} | Params={params_m:.2f}M | EasyAcc={metrics['easy_acc']*100:5.1f}% | "
            f"HardAcc={metrics['hard_acc']*100:5.1f}% | Time={elapsed:4.1f}s{depth_info}{prim_info}"
        )

    return results


class LocalTextLMDataset(Dataset):
    """Chunked LM dataset built from local repository text using MiniMind's tokenizer."""

    def __init__(self, token_ids, seq_len=128):
        n = (len(token_ids) // seq_len) * seq_len
        self.chunks = torch.tensor(token_ids[:n], dtype=torch.long).view(-1, seq_len)

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        x = self.chunks[idx]
        return x, x.clone()


def run_lm_experiment(device):
    print("\n" + "=" * 70)
    print("[3/3] Experiment B: Real Text LM Micro-Benchmark (MiniMind Tokenizer)")
    print("=" * 70)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("model")
    texts = []
    for fname in ["README.md", "README_en.md", "CODE_OF_CONDUCT.md", "LICENSE"]:
        fpath = os.path.join(os.path.dirname(__file__), "..", fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
    full_text = "\n\n".join(texts)
    token_ids = tokenizer.encode(full_text)
    split = int(len(token_ids) * 0.88)
    train_ds = LocalTextLMDataset(token_ids[:split], seq_len=128)
    val_ds = LocalTextLMDataset(token_ids[split:], seq_len=128)
    print(f"  Corpus tokens: total={len(token_ids)}, train_chunks={len(train_ds)}, val_chunks={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    configs = [
        ("MiniMind-Std-4L (AdamW)", MiniMindConfig(
            hidden_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=len(tokenizer), max_position_embeddings=256
        ), "adamw", 1e-3, "cosine"),
        ("MiniMind-Looped-1+2x4+1 (AdamW)", MiniMindConfig(
            hidden_size=256, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=len(tokenizer), max_position_embeddings=256,
            use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
            max_loops=4, loop_prior_prob=0.5, ponder_loss_coef=0.01, loop_use_ponder_loss=True,
        ), "adamw", 1e-3, "cosine"),
        ("NanoMind-Looped+PrimBank (Muon+WSD)", MiniMindConfig(
            hidden_size=256, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=len(tokenizer), max_position_embeddings=256,
            use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
            max_loops=4, loop_prior_prob=0.5, ponder_loss_coef=0.01, loop_use_ponder_loss=True,
            use_gated_attn=True, use_value_residual=True, use_resid_lambdas=True, logit_softcap=30.0,
            use_primitive_bank=True, primitive_dim=32, primitive_call_cost=1e-3,
        ), "muon", 1e-3, "wsd"),
    ]

    epochs = 15
    results = []

    for name, cfg, opt_name, lr, sched in configs:
        setup_seed(42)
        model = MiniMindForCausalLM(cfg).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        optimizer = build_optimizer(model, optimizer_name=opt_name, lr=lr, weight_decay=0.01)
        total_steps = epochs * len(train_loader)
        t0 = time.time()

        step = 0
        for ep in range(epochs):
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
        val_batches = 0
        mean_depths = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(x, labels=y, use_cache=False)
                val_loss_sum += out.loss.item()
                val_batches += 1
                if model.model.last_loop_stats is not None:
                    mean_depths.append(model.model.last_loop_stats["mean_depth"])

        val_loss = val_loss_sum / max(1, val_batches)
        val_ppl = math.exp(min(val_loss, 20.0))
        avg_depth = sum(mean_depths) / len(mean_depths) if mean_depths else None
        res = {
            "name": name,
            "params_m": params_m,
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "mean_depth": avg_depth,
            "time_s": elapsed,
        }
        results.append(res)
        depth_str = f" | mean_depth={avg_depth:.2f}" if avg_depth is not None else ""
        print(f"  {name:38s} | Params={params_m:.2f}M | ValLoss={val_loss:.4f} | PPL={val_ppl:6.2f} | Time={elapsed:4.1f}s{depth_str}")

    return results


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_unit_tests(device)
    res_a = run_reasoning_experiment(device)
    res_b = run_lm_experiment(device)

    os.makedirs("out", exist_ok=True)
    with open("out/exp_looped_results.json", "w", encoding="utf-8") as f:
        json.dump({"reasoning": res_a, "lm": res_b}, f, indent=2, ensure_ascii=False)
    print("\nSaved results to out/exp_looped_results.json")
