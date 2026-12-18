"""
Instructional Decoding SFT Dataset Generator for FoldMind.

Generates supervised fine-tuning samples across 5 categories:
  1. long_repeat:  long repetitive output -> REPEAT(LIT(...), count)
  2. ref_copy:     verbatim slice copy from registered buffer -> REF(id, start, len)
  3. map_template: structured table templating -> MAP(rows, body, sep) with json_escape/decimal
  4. mixed_tail:   free prose + instruction block + tail continuation
  5. negative:     short repeats / non-repetitive prose where instructions cost MORE tokens -> plain text
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.instruction_decoding import INST_BEGIN, INST_END


def _inst(obj: dict) -> str:
    return INST_BEGIN + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + INST_END


def generate_samples(num_samples: int = 400, seed: int = 42):
    rng = random.Random(seed)
    samples = []

    units = ["OK\n", "hello ", "01", "测试,", "AB-"]
    counts_long = [50, 100, 200, 500, 1000, 10000]
    counts_short = [2, 3]
    prose_pairs = [
        ("解释什么是三元注意力", "三元注意力在每个位置联合打分有序证据对并聚合乘积值。"),
        ("用一句话总结背压的作用", "背压让下游消费速度控制上游产出节奏，避免内存暴涨。"),
        ("写一句简短问候", "你好，祝你今天工作顺利！"),
        ("什么是UTF-8编码？", "UTF-8是一种兼容ASCII的变长Unicode字节编码。"),
        ("给我一个简短的确认回复", "收到，已确认。"),
    ]

    for i in range(num_samples):
        cat = i % 5
        if cat == 0:
            # 1. Long repetition -> REPEAT
            u = rng.choice(units)
            c = rng.choice(counts_long)
            prompt = f"[TASK:REPEAT] unit={json.dumps(u, ensure_ascii=False)} count={c}"
            target = _inst({"op": "REPEAT", "part": {"op": "LIT", "bytes": u}, "count": c})
            samples.append({"category": "long_repeat", "prompt": prompt, "response": target, "expect_inst": True})

        elif cat == 1:
            # 2. Verbatim reference copy -> REF
            start = rng.choice([0, 4, 8, 12])
            length = rng.choice([16, 32, 64, 128])
            prompt = f"[TASK:REF] buf=in_0 start={start} len={length}"
            target = _inst({"op": "REF", "id": "in_0", "start": start, "len": length})
            samples.append({"category": "ref_copy", "prompt": prompt, "response": target, "expect_inst": True})

        elif cat == 2:
            # 3. Template over structured rows -> MAP with json_escape & decimal
            fmt = rng.choice(["jsonl", "csv"])
            if fmt == "jsonl":
                prompt = "[TASK:MAP] table=rows_0 fmt=jsonl fields=name,score"
                body = {
                    "op": "SEQ",
                    "parts": [
                        {"op": "LIT", "bytes": "{\"name\":\""},
                        {"op": "REF", "id": "row.name", "enc": "json_escape"},
                        {"op": "LIT", "bytes": "\",\"score\":"},
                        {"op": "REF", "id": "row.score", "enc": "decimal"},
                        {"op": "LIT", "bytes": "}"},
                    ],
                }
            else:
                prompt = "[TASK:MAP] table=rows_0 fmt=csv fields=name,score"
                body = {
                    "op": "SEQ",
                    "parts": [
                        {"op": "REF", "id": "row.name", "enc": "raw"},
                        {"op": "LIT", "bytes": ","},
                        {"op": "REF", "id": "row.score", "enc": "decimal"},
                    ],
                }
            target = _inst({"op": "MAP", "rows": "rows_0", "body": body, "sep": {"op": "LIT", "bytes": "\n"}})
            samples.append({"category": "map_template", "prompt": prompt, "response": target, "expect_inst": True})

        elif cat == 3:
            # 4. Mixed prose + instruction + tail continuation
            u = rng.choice(["A", "B", "*"])
            c = rng.choice([40, 80, 120])
            prompt = f"[TASK:MIXED] unit={u} count={c}"
            target = "结果:" + _inst({"op": "REPEAT", "part": {"op": "LIT", "bytes": u}, "count": c}) + "完成。"
            samples.append({"category": "mixed_tail", "prompt": prompt, "response": target, "expect_inst": True})

        else:
            # 5. Negative examples (short repeat or non-repetitive prose -> plain text!)
            if rng.random() < 0.5:
                u = rng.choice(["hi", "ok", "1"])
                c = rng.choice(counts_short)
                prompt = f"[TASK:REPEAT] unit={json.dumps(u, ensure_ascii=False)} count={c}"
                target = u * c
            else:
                q, a = rng.choice(prose_pairs)
                prompt = f"[TASK:PROSE] {q}"
                target = a
            samples.append({"category": "negative", "prompt": prompt, "response": target, "expect_inst": False})

    return samples


def main():
    parser = argparse.ArgumentParser(description="Generate FoldMind Instructional Decoding SFT dataset")
    parser.add_argument("--out_train", type=str, default="dataset/inst_sft_train.jsonl")
    parser.add_argument("--out_val", type=str, default="dataset/inst_sft_val.jsonl")
    parser.add_argument("--num_train", type=int, default=400)
    parser.add_argument("--num_val", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
    train_s = generate_samples(args.num_train, seed=args.seed)
    val_s = generate_samples(args.num_val, seed=args.seed + 1000)

    for path, data in ((args.out_train, train_s), (args.out_val, val_s)):
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Generated {len(train_s)} train samples -> {args.out_train}")
    print(f"Generated {len(val_s)} val samples -> {args.out_val}")


if __name__ == "__main__":
    main()
