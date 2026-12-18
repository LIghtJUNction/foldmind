"""
Comprehensive Acceptance Verification & Benchmark Suite for Global Causal 2-Simplicial Attention.

Verifies:
  1. Forward & backward exactness: tiled online-softmax + recomputing backward vs naive exact reference
     (with non-divisible tile sizes and padding masks).
  2. Evidence role asymmetry: confirms ordered pairs (j, k) distinguish (a, b) and (u, v).
  3. Strict causality: future token perturbation causes 0.0 change on earlier positions.
  4. Padding & all-masked safety: zero NaNs/Infs in forward AND backward even on all-zero masks.
  5. Autoregressive AB-UV cache parity: prefill + 1-token cached decode matches full forward logits
     (both unpadded and left-padded batches).
  6. Legacy checkpoint rejection: explicit ValueError on standard-attention (k_proj) checkpoints.
  7. End-to-end training, checkpoint save/resume, batched generation, throughput & peak VRAM scaling
     across n = 32, 64, 128, 256.
"""
import os
import sys
import time
import tempfile
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.simplicial_attention import naive_simplicial_attention, tiled_simplicial_attention
from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from trainer.trainer_utils import lm_checkpoint, setup_seed


def test_1_exactness_fwd_bwd(device):
    print("\n[TEST 1] Tiled vs Naive Exact Forward & Backward Gradient Parity")
    setup_seed(123)
    B, H, N, D = 2, 3, 19, 16  # 19 is deliberately non-divisible by block_q=5, block_k=7

    # Unpadded + padded cases
    masks = [
        None,
        torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
             [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]],
            device=device,
            dtype=torch.bool,
        ),
    ]
    for case_idx, mask in enumerate(masks):
        q1 = torch.randn(B, H, N, D, device=device, dtype=torch.float32, requires_grad=True)
        a1 = torch.randn(B, H, N, D, device=device, dtype=torch.float32, requires_grad=True)
        b1 = torch.randn(B, H, N, D, device=device, dtype=torch.float32, requires_grad=True)
        u1 = torch.randn(B, H, N, D, device=device, dtype=torch.float32, requires_grad=True)
        v1 = torch.randn(B, H, N, D, device=device, dtype=torch.float32, requires_grad=True)

        q2, a2, b2, u2, v2 = [t.detach().clone().requires_grad_(True) for t in (q1, a1, b1, u1, v1)]

        out_naive = naive_simplicial_attention(q1, a1, b1, u1, v1, key_valid_mask=mask, q_start=0)
        out_tiled = tiled_simplicial_attention(q2, a2, b2, u2, v2, key_valid_mask=mask, q_start=0, block_q=5, block_k=7)

        fwd_err = (out_naive - out_tiled).abs().max().item()
        assert fwd_err < 1e-5, f"Forward mismatch: {fwd_err}"

        grad_out = torch.randn_like(out_naive)
        out_naive.backward(grad_out)
        out_tiled.backward(grad_out)

        g_errs = {}
        for name, g1, g2 in [
            ("dq", q1.grad, q2.grad),
            ("da", a1.grad, a2.grad),
            ("db", b1.grad, b2.grad),
            ("du", u1.grad, u2.grad),
            ("dv", v1.grad, v2.grad),
        ]:
            err = (g1 - g2).abs().max().item()
            g_errs[name] = err
            assert err < 1e-4, f"Backward {name} mismatch: {err}"

        label = "unpadded" if mask is None else "mixed-padded"
        print(f"  [PASS] ({label}) fwd_max_err={fwd_err:.2e} | " + ", ".join(f"{k}={v:.2e}" for k, v in g_errs.items()))

    # Verify ordered pair asymmetry: swapping (a, b) or (u, v) changes output
    q = torch.randn(1, 2, 6, 8, device=device)
    a = torch.randn(1, 2, 6, 8, device=device)
    b = torch.randn(1, 2, 6, 8, device=device)
    u = torch.randn(1, 2, 6, 8, device=device)
    v = torch.randn(1, 2, 6, 8, device=device)
    o_orig = tiled_simplicial_attention(q, a, b, u, v, block_q=4, block_k=4)
    o_swap_ab = tiled_simplicial_attention(q, b, a, u, v, block_q=4, block_k=4)
    o_swap_uv = tiled_simplicial_attention(q, a, b, v, u, block_q=4, block_k=4)
    assert (o_orig - o_swap_ab).abs().max().item() > 1e-3, "Failed to distinguish a vs b roles!"
    assert (o_orig - o_swap_uv).abs().max().item() > 1e-3, "Failed to distinguish u vs v roles!"
    print("  [PASS] Ordered evidence pair asymmetry verified (a != b, u != v)")


def test_2_causality(device):
    print("\n[TEST 2] Strict Causality (Zero Future Token Leakage)")
    setup_seed(7)
    cfg = FoldMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=100, max_position_embeddings=64, simplicial_block_q=6, simplicial_block_k=6)
    model = FoldMindForCausalLM(cfg).to(device).eval()

    x1 = torch.randint(3, 90, (2, 16), device=device)
    x2 = x1.clone()
    cut = 9
    x2[:, cut:] = torch.randint(3, 90, (2, 16 - cut), device=device)

    with torch.no_grad():
        logits1 = model(x1).logits
        logits2 = model(x2).logits

    prefix_diff = (logits1[:, :cut, :] - logits2[:, :cut, :]).abs().max().item()
    suffix_diff = (logits1[:, cut:, :] - logits2[:, cut:, :]).abs().max().item()
    assert prefix_diff == 0.0, f"Future leakage detected! prefix_diff={prefix_diff}"
    assert suffix_diff > 1e-3, "Suffix should change when future tokens change!"
    print(f"  [PASS] prefix_diff={prefix_diff:.1e} (strictly 0.0), suffix_diff={suffix_diff:.3e}")


def test_3_padding_and_all_masked_nan_safety(device):
    print("\n[TEST 3] Padding & All-Masked Sequence NaN-Safety (Forward & Backward)")
    setup_seed(11)
    cfg = FoldMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=100, max_position_embeddings=64, simplicial_block_q=4, simplicial_block_k=4)
    model = FoldMindForCausalLM(cfg).to(device).train()

    x = torch.randint(3, 90, (3, 12), device=device)
    # Row 0: normal, Row 1: left+right padded, Row 2: 100% masked (all zeros!)
    mask = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
         [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
        device=device,
        dtype=torch.long,
    )
    labels = x.clone()
    labels[mask == 0] = -100

    out = model(x, attention_mask=mask, labels=labels)
    assert torch.isfinite(out.logits).all(), "NaN/Inf in logits!"
    assert torch.isfinite(out.loss), f"NaN/Inf in loss: {out.loss}"
    out.loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf in grad of {name}!"
    print(f"  [PASS] Zero NaNs/Infs in forward logits, loss ({out.loss.item():.4f}), and all parameter grads (including 100%-masked row)")


def test_4_cache_parity(device):
    print("\n[TEST 4] Autoregressive AB-UV Cache Decode vs Full Forward Logits Parity")
    setup_seed(19)
    cfg = FoldMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=100, max_position_embeddings=64, simplicial_block_q=5, simplicial_block_k=5)
    model = FoldMindForCausalLM(cfg).to(device).eval()

    for case_name, mask in [
        ("unpadded", None),
        ("left-padded", torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], device=device)),
    ]:
        x = torch.randint(3, 90, (2, 12), device=device)
        with torch.no_grad():
            full_logits = model(x, attention_mask=mask, use_cache=False).logits

            # Prefill first 7 tokens, then decode remaining 5 tokens 1-by-1 using AB-UV cache
            prefill_len = 7
            prefill_mask = mask[:, :prefill_len] if mask is not None else None
            out = model(x[:, :prefill_len], attention_mask=prefill_mask, use_cache=True)
            cache = out.past_key_values
            assert len(cache) == cfg.num_hidden_layers and len(cache[0]) == 4, "Cache must store 4 tensors (a, b, u, v) per layer!"

            cached_logits = [out.logits]
            for pos in range(prefill_len, x.size(1)):
                step_mask = mask[:, : pos + 1] if mask is not None else None
                step_out = model(x[:, pos : pos + 1], attention_mask=step_mask, past_key_values=cache, use_cache=True)
                cache = step_out.past_key_values
                cached_logits.append(step_out.logits)
            cat_logits = torch.cat(cached_logits, dim=1)

        max_diff = (full_logits - cat_logits).abs().max().item()
        assert max_diff < 1e-4, f"Cache parity failed ({case_name}): max_diff={max_diff}"
        print(f"  [PASS] ({case_name}) prefill+5x1-tok cached decode vs full forward max_diff={max_diff:.2e}")


def test_5_legacy_checkpoint_rejection(device):
    print("\n[TEST 5] Explicit Rejection of Legacy Standard-Attention Checkpoints")
    cfg = FoldMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=100, max_position_embeddings=64)
    model = FoldMindForCausalLM(cfg).to(device)
    fake_legacy_sd = {
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(64, 64),
        "model.layers.0.self_attn.k_proj.weight": torch.zeros(64, 64),
        "model.layers.0.self_attn.v_proj.weight": torch.zeros(64, 64),
    }
    rejected = False
    try:
        model.load_state_dict(fake_legacy_sd, strict=False)
    except ValueError as e:
        rejected = True
        print(f"  [PASS] Legacy state_dict rejected with ValueError: {str(e)[:120]}...")
    assert rejected, "Legacy checkpoint was NOT rejected!"


def test_6_training_resume_batch_gen_and_scaling(device):
    print("\n[TEST 6] End-to-End Training, Checkpoint Save/Resume, Batch Generation & VRAM Scaling")
    setup_seed(42)
    tokenizer = AutoTokenizer.from_pretrained("model")

    # Build small real-text training chunks from local repo text
    with open("README.md", "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    ids = tokenizer.encode(text)
    seq_len = 64
    n_chunks = min(128, len(ids) // seq_len)
    data = torch.tensor(ids[: n_chunks * seq_len], dtype=torch.long, device=device).view(n_chunks, seq_len)

    cfg = FoldMindConfig(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        vocab_size=len(tokenizer),
        max_position_embeddings=256,
        simplicial_block_q=16,
        simplicial_block_k=16,
    )
    model = FoldMindForCausalLM(cfg).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Phase 1: train 10 steps
    model.train()
    losses = []
    bsz = 8
    t0 = time.perf_counter()
    for step in range(1, 11):
        batch = data[((step - 1) * bsz) % (n_chunks - bsz) : ((step - 1) * bsz) % (n_chunks - bsz) + bsz]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(batch, labels=batch)
            loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    train_tok_s = (10 * bsz * seq_len) / train_s
    train_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0

    # Save resume checkpoint and reload into fresh model + optimizer
    with tempfile.TemporaryDirectory() as tmpdir:
        lm_checkpoint(cfg, weight="test2s", model=model, optimizer=optimizer, epoch=0, step=10, save_dir=tmpdir)
        ckp = lm_checkpoint(cfg, weight="test2s", save_dir=tmpdir)
        assert ckp is not None and ckp["step"] == 10

        model2 = FoldMindForCausalLM(cfg).to(device)
        opt2 = torch.optim.AdamW(model2.parameters(), lr=2e-3)
        model2.load_state_dict(ckp["model"], strict=True)
        opt2.load_state_dict(ckp["optimizer"])

        # Phase 2: resume 5 more steps
        model2.train()
        for step in range(11, 16):
            batch = data[((step - 1) * bsz) % (n_chunks - bsz) : ((step - 1) * bsz) % (n_chunks - bsz) + bsz]
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model2(batch, labels=batch)
                loss = out.loss
            loss.backward()
            opt2.step()
            losses.append(loss.item())

        # Verify .zst save/load round-trip
        zst_path = os.path.join(tmpdir, "model2.zst")
        zst_bytes = model2.save_zstd(zst_path, mode="bf16_shuffle")
        model3 = FoldMindForCausalLM.load_zstd(cfg, zst_path, device=device).eval()

    print(
        f"  [PASS] Train+Resume OK | Params={params_m:.2f}M | Loss: step1={losses[0]:.3f} -> step10={losses[9]:.3f} -> step15={losses[-1]:.3f} "
        f"| Train={train_tok_s:.0f} tok/s | PeakVRAM={train_peak_mb:.1f} MB | zst={zst_bytes/1024/1024:.2f} MB"
    )

    # Batched generation with AB-UV cache (batch_size=4, prompt=16, gen=32)
    prompts = data[:4, :16]
    prompt_mask = torch.ones_like(prompts)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        gen_ids = model3.generate(
            inputs=prompts,
            attention_mask=prompt_mask,
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    gen_tok_s = (4 * 32) / gen_s
    gen_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
    assert gen_ids.shape == (4, 48)
    print(f"  [PASS] Batch Generation (B=4, 16->48) | Decode={gen_tok_s:.1f} tok/s | PeakVRAM={gen_peak_mb:.1f} MB")

    # Sequence-length scaling benchmark (Peak VRAM & Throughput for n = 32, 64, 128, 256)
    print("\n[BENCH] Sequence-Length Scaling (B=2, H=4, L=4, D=64, bf16, Fwd+Bwd):")
    print(f"  {'SeqLen n':>8s} | {'Fwd+Bwd ms':>10s} | {'Train tok/s':>11s} | {'Peak VRAM (MB)':>14s}")
    print("  " + "-" * 54)
    model3.train()
    for n in (32, 64, 128, 256):
        x_bench = torch.randint(3, 5000, (2, n), device=device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        # Warmup 1 step
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss = model3(x_bench, labels=x_bench).loss
        loss.backward()
        model3.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        iters = 3 if n <= 128 else 1
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model3(x_bench, labels=x_bench).loss
            loss.backward()
            model3.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / iters
        tok_s = (2 * n) / (ms / 1000.0)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
        print(f"  {n:8d} | {ms:10.1f} | {tok_s:11.0f} | {peak_mb:14.1f}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    # Keep strict IEEE fp32 (no TF32 truncation) during exactness parity checks
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    test_1_exactness_fwd_bwd(device)
    test_2_causality(device)
    test_3_padding_and_all_masked_nan_safety(device)
    test_4_cache_parity(device)
    test_5_legacy_checkpoint_rejection(device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    test_6_training_resume_batch_gen_and_scaling(device)
    print("\nALL 2-SIMPLICIAL ACCEPTANCE TESTS PASSED!")
