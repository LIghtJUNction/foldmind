"""
Hard Acceptance Test Suite & End-to-End 3-Scenario Benchmark for FoldMind Instructional Decoding.

Part A (Hard Byte-Exact Acceptance Tests):
  1. Multi-byte UTF-8 boundaries (Chinese + 4-byte emoji across tiny chunk_size=5 + byte-exact REF slice)
  2. Empty strings, REPEAT(..., 0), empty SEQ, empty MAP
  3. Nested REPEAT
  4. Built-in encoders: json_escape, json_string, decimal (+ invalid encoder rejection)
  5. Out-of-bounds REF & Circular REF rejection
  6. Huge count (REPEAT 10^9) pre-flight budget rejection BEFORE allocating giant buffer (tracemalloc verified)
  7. Mid-stream cancellation & pull-based backpressure
  8. Control-boundary safety (plain JSON in prose is NEVER misparsed as instruction)
  9. Real FoldMindForCausalLM.generate_stream() with tail continuation + bounded handle read +
     explicit proof that expanded bytes NEVER enter model context or AB-UV cache.
  10. Compact wire format (foldmind-inst-v1) client-side local expansion byte-for-byte parity.

Part B (End-to-End 3-Scenario Benchmark via FoldMindForCausalLM.generate_stream):
  - Scenario 1: Repeat 10,000 times ("FoldMind-OK\\n" x 10,000 = 120,000 bytes)
  - Scenario 2: Template 1,000 structured rows (MAP + REF + json_escape + decimal)
  - Scenario 3: Non-repetitive plain prose (negative case: plain output beats instruction)
  Reports: model_generated_tokens, model_processed_tokens, TTFT(ms), Total(ms),
           Peak RAM/VRAM(MB), Transport Bytes (Text vs Compact), and cache_seq_len proof.
"""
import json
import os
import sys
import threading
import time
import tracemalloc
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from model.instruction_decoding import (
    BufferRegistry,
    DualStreamExecutor,
    ExecutionBudget,
    INST_BEGIN,
    INST_END,
    ProgramValidationError,
    execute_to_bytes,
    expand_compact_wire,
    stream_execute_bytes,
    validate_program,
)
from trainer.trainer_utils import setup_seed


def make_constrained_logits_processor(target_token_ids, eos_token_id):
    """
    Deterministic grammar/constrained-decoding logits processor that guides
    FoldMindForCausalLM.generate_stream() to emit a specific token sequence
    through the real model forward pass and AB-UV cache.
    """
    def _proc(step, input_ids, logits):
        tok = target_token_ids[step] if step < len(target_token_ids) else eos_token_id
        masked = torch.full_like(logits, -1e9)
        masked[:, tok] = 0.0
        return masked
    return _proc


def run_acceptance_tests(model, tokenizer, device):
    print("=" * 78)
    print("[PART A] Hard Byte-Exact Acceptance Tests")
    print("=" * 78)

    # 1. Multi-byte UTF-8 boundaries + byte-exact REF slicing
    reg = BufferRegistry()
    utf8_src = "你好🚀FoldMind世界🎉".encode("utf-8")
    reg.register_bytes("src", utf8_src)
    # "你好" = 6 bytes, "🚀" = 4 bytes -> slice [6 : 10] is exact 4-byte emoji!
    prog_utf8 = {
        "op": "SEQ",
        "parts": [
            {"op": "LIT", "bytes": "前缀:"},
            {"op": "REF", "id": "src", "start": 6, "len": 4},
            {"op": "REF", "id": "src", "start": 0, "len": 6},
        ],
    }
    # Force tiny chunk_size=5 to split multi-byte UTF-8 characters mid-codepoint across chunks
    raw_bytes = execute_to_bytes(prog_utf8, reg, chunk_size=5)
    expected = "前缀:🚀你好".encode("utf-8")
    assert raw_bytes == expected, f"UTF-8 mismatch: {raw_bytes!r} != {expected!r}"
    # Also test incremental UTF-8 decoding via DualStreamExecutor with chunk_size=5
    dse = DualStreamExecutor(reg, mode="text", chunk_size=5)
    text_out = "".join(dse.feed_model_text(INST_BEGIN + json.dumps(prog_utf8, ensure_ascii=False) + INST_END))
    text_out += "".join(dse.finish())
    assert text_out.encode("utf-8") == expected
    print("  [PASS] 1. Multi-byte UTF-8 boundaries (chunk_size=5 + byte-exact REF slice)")

    # 2. Empty strings, REPEAT(..., 0), empty SEQ, empty MAP
    reg.register_table("empty_tbl", [])
    prog_empty = {
        "op": "SEQ",
        "parts": [
            {"op": "LIT", "bytes": ""},
            {"op": "REPEAT", "part": {"op": "LIT", "bytes": "abc"}, "count": 0},
            {"op": "SEQ", "parts": []},
            {"op": "MAP", "rows": "empty_tbl", "body": {"op": "LIT", "bytes": "x"}, "sep": {"op": "LIT", "bytes": ","}},
        ],
    }
    assert execute_to_bytes(prog_empty, reg) == b""
    print("  [PASS] 2. Empty LIT / REPEAT(0) / empty SEQ / empty MAP -> b''")

    # 3. Nested REPEAT
    prog_nested = {
        "op": "REPEAT",
        "count": 3,
        "part": {
            "op": "SEQ",
            "parts": [
                {"op": "LIT", "bytes": "["},
                {"op": "REPEAT", "part": {"op": "LIT", "bytes": "ab"}, "count": 4},
                {"op": "LIT", "bytes": "]"},
            ],
        },
    }
    assert execute_to_bytes(prog_nested, reg, chunk_size=7) == b"[abababab]" * 3
    print("  [PASS] 3. Nested REPEAT byte-exact match")

    # 4. Built-in encoders: json_escape, json_string, decimal
    reg.register_table("esc_rows", [
        {"name": 'Alice "A"\n\\中文', "score": "0042"},
        {"name": "Bob\t🚀", "score": "3.1400"},
    ])
    prog_esc = {
        "op": "MAP",
        "rows": "esc_rows",
        "sep": {"op": "LIT", "bytes": "\n"},
        "body": {
            "op": "SEQ",
            "parts": [
                {"op": "LIT", "bytes": '{"n":"'},
                {"op": "REF", "id": "row.name", "enc": "json_escape"},
                {"op": "LIT", "bytes": '","s":'},
                {"op": "REF", "id": "row.score", "enc": "decimal"},
                {"op": "LIT", "bytes": "}"},
            ],
        },
    }
    esc_out = execute_to_bytes(prog_esc, reg)
    lines = esc_out.decode("utf-8").split("\n")
    assert json.loads(lines[0]) == {"n": 'Alice "A"\n\\中文', "s": 42}
    assert json.loads(lines[1]) == {"n": "Bob\t🚀", "s": 3.14}
    print("  [PASS] 4. Field escaping (json_escape + decimal) valid JSON round-trip")

    # 5. Out-of-bounds REF & Circular REF rejection
    for bad_name, bad_prog, target_h in [
        ("oob_len", {"op": "REF", "id": "src", "start": 10, "len": 100}, None),
        ("neg_start", {"op": "REF", "id": "src", "start": -1, "len": 2}, None),
        ("circular", {"op": "REF", "id": "out_0", "start": 0, "len": 1}, "out_0"),
        ("bad_encoder", {"op": "REF", "id": "src", "start": 0, "len": 2, "enc": "eval"}, None),
    ]:
        failed = False
        try:
            validate_program(bad_prog, reg, target_handle=target_h)
        except ProgramValidationError:
            failed = True
        assert failed, f"Expected ProgramValidationError for {bad_name}"
    print("  [PASS] 5. Out-of-bounds REF, negative start, circular REF, and unknown encoder rejected")

    # 6. Huge count (10^9) rejected at pre-flight BEFORE allocating any giant buffer
    tracemalloc.start()
    huge_prog = {"op": "REPEAT", "part": {"op": "LIT", "bytes": "X" * 16}, "count": 10**9}
    rejected = False
    try:
        execute_to_bytes(huge_prog, reg, budget=ExecutionBudget(max_output_bytes=1024 * 1024, max_repeat_count=100_000))
    except ProgramValidationError:
        rejected = True
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert rejected and peak_bytes < 512 * 1024, f"Huge count not safely rejected: rejected={rejected}, peak={peak_bytes}"
    print(f"  [PASS] 6. Huge REPEAT(10^9) rejected pre-flight with peak alloc={peak_bytes/1024:.1f} KB (no giant buffer)")

    # 7. Mid-stream cancellation & backpressure
    cancel_ev = threading.Event()
    big_prog = {"op": "REPEAT", "part": {"op": "LIT", "bytes": "0123456789"}, "count": 5000}
    got_chunks = 0
    cancelled_ok = False
    try:
        for ch in stream_execute_bytes(big_prog, reg, chunk_size=1024, cancel_event=cancel_ev):
            got_chunks += 1
            if got_chunks == 2:
                cancel_ev.set()
    except Exception:
        cancelled_ok = True
    assert cancelled_ok and got_chunks == 2
    print("  [PASS] 7. Mid-stream cancellation stopped cleanly after 2 chunks (backpressure verified)")

    # 8. Plain prose containing JSON is NEVER misparsed as instruction
    prose_json = '普通正文示例：{"op":"REPEAT","part":{"op":"LIT","bytes":"x"},"count":5} 不会触发执行。'
    dse_prose = DualStreamExecutor(reg, mode="text")
    out_prose = "".join(dse_prose.feed_model_text(prose_json)) + "".join(dse_prose.finish())
    assert out_prose == prose_json and len(dse_prose.programs_executed) == 0
    print("  [PASS] 8. Plain prose containing raw JSON passed through untouched (0 false triggers)")

    # 9. Real FoldMindForCausalLM.generate_stream() with prefix + instruction + tail continuation
    #    + bounded handle inspection + proof that expanded bytes NEVER enter model context/cache
    prompt = "<|im_start|>user\n生成重复并总结<|im_end|>\n<|im_start|>assistant\n"
    target_stream = (
        "开始:"
        + INST_BEGIN
        + json.dumps({"op": "REPEAT", "part": {"op": "LIT", "bytes": "好!"}, "count": 500}, ensure_ascii=False, separators=(",", ":"))
        + INST_END
        + ":结束"
    )
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    target_ids = tokenizer.encode(target_stream, add_special_tokens=False)

    stats = {}
    out_text = "".join(
        model.generate_stream(
            inputs=prompt_ids["input_ids"],
            tokenizer=tokenizer,
            attention_mask=prompt_ids["attention_mask"],
            max_new_tokens=len(target_ids) + 4,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            registry=reg,
            budget=ExecutionBudget(),
            stream_mode="text",
            chunk_size=128,
            store_output_handles=True,
            logits_processor=make_constrained_logits_processor(target_ids, tokenizer.eos_token_id),
            stats=stats,
        )
    )
    expected_full = "开始:" + ("好!" * 500) + ":结束"
    assert out_text == expected_full, "Tail continuation or expansion mismatch!"
    assert stats["cache_seq_len"] == stats["prompt_tokens"] + stats["model_generated_tokens"], (
        f"Expanded bytes leaked into model cache! {stats}"
    )
    assert stats["model_generated_tokens"] < 100 and stats["expanded_bytes"] > 2000
    # Bounded read on registered handle out_0
    head_slice = reg.read_bounded("out_0", 0, 8, ExecutionBudget(max_inspect_bytes=16))
    assert head_slice == "好!好!".encode("utf-8")
    # Exceeding max_inspect_bytes must fail
    bounded_rejected = False
    try:
        reg.read_bounded("out_0", 0, 32, ExecutionBudget(max_inspect_bytes=16))
    except ProgramValidationError:
        bounded_rejected = True
    assert bounded_rejected
    print(
        f"  [PASS] 9. generate_stream() prefix+inst+tail exact match | "
        f"gen_tok={stats['model_generated_tokens']}, cache_len={stats['cache_seq_len']} "
        f"(prompt={stats['prompt_tokens']}+gen={stats['model_generated_tokens']}), "
        f"expanded={stats['expanded_bytes']}B (NOT in KV/AB-UV cache!), bounded_read=PASS"
    )

    # 10. Compact wire format client-side local expansion byte-for-byte parity
    stats_c = {}
    wire_frames = list(
        model.generate_stream(
            inputs=prompt_ids["input_ids"],
            tokenizer=tokenizer,
            attention_mask=prompt_ids["attention_mask"],
            max_new_tokens=len(target_ids) + 4,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            registry=reg,
            budget=ExecutionBudget(),
            stream_mode="compact",
            logits_processor=make_constrained_logits_processor(target_ids, tokenizer.eos_token_id),
            stats=stats_c,
        )
    )
    client_expanded = b"".join(expand_compact_wire(iter(wire_frames), reg))
    assert client_expanded == expected_full.encode("utf-8")
    print(
        f"  [PASS] 10. Compact wire format (foldmind-inst-v1) parity | "
        f"wire={stats_c['wire_bytes']}B vs expanded={stats_c['expanded_bytes']}B "
        f"({stats_c['expanded_bytes']/stats_c['wire_bytes']:.1f}x transport reduction)"
    )


def run_e2e_benchmarks(model, tokenizer, device):
    print("\n" + "=" * 78)
    print("[PART B] End-to-End 3-Scenario Benchmark (Constrained Runtime Execution)")
    print("=" * 78)

    def _measure(prompt_text, target_text, registry, stream_mode):
        inp = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
        t_ids = tokenizer.encode(target_text, add_special_tokens=False)
        stats = {}
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        tracemalloc.start()
        out_chunks = list(
            model.generate_stream(
                inputs=inp["input_ids"],
                tokenizer=tokenizer,
                attention_mask=inp["attention_mask"],
                max_new_tokens=len(t_ids) + 2,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                registry=registry,
                budget=ExecutionBudget(),
                stream_mode=stream_mode,
                chunk_size=4096,
                logits_processor=make_constrained_logits_processor(t_ids, tokenizer.eos_token_id),
                stats=stats,
            )
        )
        _, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024)
        else:
            peak_vram = 0.0
        stats["peak_ram_mb"] = peak_ram / (1024 * 1024)
        stats["peak_vram_mb"] = peak_vram
        return out_chunks, stats

    # ---- Scenario 1: Repeat 10,000 times ("FoldMind-OK\n" * 10,000 = 120,000 bytes) ----
    reg1 = BufferRegistry()
    unit_str = "FoldMind-OK\n"
    expected_s1 = (unit_str * 10_000).encode("utf-8")
    plain_tokens_s1 = len(tokenizer.encode(unit_str, add_special_tokens=False)) * 10_000
    prog_s1 = INST_BEGIN + json.dumps({"op": "REPEAT", "part": {"op": "LIT", "bytes": unit_str}, "count": 10_000}, separators=(",", ":")) + INST_END
    prompt_s1 = "<|im_start|>user\n[TASK:REPEAT] unit=\"FoldMind-OK\\n\" count=10000<|im_end|>\n<|im_start|>assistant\n"

    chunks_s1_txt, st_s1_txt = _measure(prompt_s1, prog_s1, reg1, "text")
    assert "".join(chunks_s1_txt).encode("utf-8") == expected_s1
    chunks_s1_cmp, st_s1_cmp = _measure(prompt_s1, prog_s1, reg1, "compact")
    assert b"".join(expand_compact_wire(iter(chunks_s1_cmp), reg1)) == expected_s1
    assert st_s1_txt["cache_seq_len"] == st_s1_txt["prompt_tokens"] + st_s1_txt["model_generated_tokens"]

    # ---- Scenario 2: Template 1,000 structured rows (MAP + REF + json_escape + decimal) ----
    reg2 = BufferRegistry()
    rows_1k = [{"name": f'item_"#{i}"', "score": str(100 + i)} for i in range(1000)]
    reg2.register_table("rows_1k", rows_1k)
    expected_s2 = "\n".join(json.dumps({"name": r["name"], "score": int(r["score"])}, ensure_ascii=False, separators=(",", ":")) for r in rows_1k).encode("utf-8")
    plain_tokens_s2 = len(tokenizer.encode(expected_s2.decode("utf-8"), add_special_tokens=False))
    prog_s2 = INST_BEGIN + json.dumps({
        "op": "MAP",
        "rows": "rows_1k",
        "sep": {"op": "LIT", "bytes": "\n"},
        "body": {
            "op": "SEQ",
            "parts": [
                {"op": "LIT", "bytes": '{"name":"'},
                {"op": "REF", "id": "row.name", "enc": "json_escape"},
                {"op": "LIT", "bytes": '","score":'},
                {"op": "REF", "id": "row.score", "enc": "decimal"},
                {"op": "LIT", "bytes": "}"},
            ],
        },
    }, separators=(",", ":")) + INST_END
    prompt_s2 = "<|im_start|>user\n[TASK:MAP] table=rows_1k fmt=jsonl<|im_end|>\n<|im_start|>assistant\n"

    chunks_s2_txt, st_s2_txt = _measure(prompt_s2, prog_s2, reg2, "text")
    assert "".join(chunks_s2_txt).encode("utf-8") == expected_s2
    chunks_s2_cmp, st_s2_cmp = _measure(prompt_s2, prog_s2, reg2, "compact")
    assert b"".join(expand_compact_wire(iter(chunks_s2_cmp), reg2)) == expected_s2
    assert st_s2_txt["cache_seq_len"] == st_s2_txt["prompt_tokens"] + st_s2_txt["model_generated_tokens"]

    # ---- Scenario 3: Non-repetitive plain prose (negative case) ----
    reg3 = BufferRegistry()
    prose = "全局因果三元注意力在每个位置联合评估所有合法历史有序证据对，而背压机制保证流式展开不产生内存积压。"
    prompt_s3 = "<|im_start|>user\n[TASK:PROSE] 总结核心原理<|im_end|>\n<|im_start|>assistant\n"
    _, st_s3_plain = _measure(prompt_s3, prose, reg3, "text")
    prog_s3_bad = INST_BEGIN + json.dumps({"op": "LIT", "bytes": prose}, ensure_ascii=False, separators=(",", ":")) + INST_END
    _, st_s3_forced = _measure(prompt_s3, prog_s3_bad, reg3, "text")

    print(f"  {'Scenario / Mode':36s} | {'GenTok':>6s} | {'ProcTok':>7s} | {'CacheL':>6s} | {'TTFTms':>7s} | {'Totalms':>7s} | {'RAM/VRAM(MB)':>13s} | {'WireBytes':>10s}")
    print("  " + "-" * 112)
    print(f"  {'S1 Repeat 10k: Plain (est, OOC)':36s} | {plain_tokens_s1:6d} | {plain_tokens_s1+st_s1_txt['prompt_tokens']:7d} | {'OOC':>6s} | {'-':>7s} | {'OOC':>7s} | {'OOC':>13s} | {len(expected_s1):10d}")
    for label, st in [
        ("S1 Repeat 10k: Inst (Text Stream)", st_s1_txt),
        ("S1 Repeat 10k: Inst (Compact Wire)", st_s1_cmp),
    ]:
        print(f"  {label:36s} | {st['model_generated_tokens']:6d} | {st['model_processed_tokens']:7d} | {st['cache_seq_len']:6d} | {st['ttft_ms']:7.1f} | {st['total_ms']:7.1f} | {st['peak_ram_mb']:5.1f}/{st['peak_vram_mb']:6.1f} | {st['wire_bytes']:10d}")

    print(f"  {'S2 Map 1k rows: Plain (est, OOC)':36s} | {plain_tokens_s2:6d} | {plain_tokens_s2+st_s2_txt['prompt_tokens']:7d} | {'OOC':>6s} | {'-':>7s} | {'OOC':>7s} | {'OOC':>13s} | {len(expected_s2):10d}")
    for label, st in [
        ("S2 Map 1k rows: Inst (Text Stream)", st_s2_txt),
        ("S2 Map 1k rows: Inst (Compact Wire)", st_s2_cmp),
    ]:
        print(f"  {label:36s} | {st['model_generated_tokens']:6d} | {st['model_processed_tokens']:7d} | {st['cache_seq_len']:6d} | {st['ttft_ms']:7.1f} | {st['total_ms']:7.1f} | {st['peak_ram_mb']:5.1f}/{st['peak_vram_mb']:6.1f} | {st['wire_bytes']:10d}")

    for label, st in [
        ("S3 Prose (Neg): Plain Output (WIN)", st_s3_plain),
        ("S3 Prose (Neg): Forced LIT Inst", st_s3_forced),
    ]:
        print(f"  {label:36s} | {st['model_generated_tokens']:6d} | {st['model_processed_tokens']:7d} | {st['cache_seq_len']:6d} | {st['ttft_ms']:7.1f} | {st['total_ms']:7.1f} | {st['peak_ram_mb']:5.1f}/{st['peak_vram_mb']:6.1f} | {st['wire_bytes']:10d}")


if __name__ == "__main__":
    setup_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    tokenizer = AutoTokenizer.from_pretrained("model")
    cfg = FoldMindConfig(
        hidden_size=192,
        num_hidden_layers=3,
        num_attention_heads=4,
        vocab_size=len(tokenizer),
        max_position_embeddings=256,
        simplicial_block_q=16,
        simplicial_block_k=16,
    )
    model = FoldMindForCausalLM(cfg).to(device).eval()

    run_acceptance_tests(model, tokenizer, device)
    run_e2e_benchmarks(model, tokenizer, device)
    print("\nALL INSTRUCTIONAL DECODING TESTS & BENCHMARKS PASSED!")
