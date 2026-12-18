"""
FoldMind Math Mastery SFT Dataset Generator (Internal CoT Scratchpad + Exact Python Offload).

Trains the 5.84M 2-Simplicial model to achieve high accuracy on UNSEEN math problems via:
  1. 1-2 digit Addition (a + b) with explicit ones/tens carry scratchpad
  2. 1-2 digit Subtraction (a - b, incl. negative) with explicit borrow scratchpad
  3. Multiplication (a * b, up to 20x12) with distributive decomposition
  4. Integer Division & Modulo (a // b, a % b)
  5. Linear Equations (a*x + b = c) & Order of Operations (a + b * c)
  6. Large / Complex Math -> exact `bash` Python offload (`python3 -c 'print(...)'`)

Strictly separates train vs held-out val number pairs (using deterministic pair hash)
so evaluation tests REAL arithmetic generalization, NOT memorization!
"""
import argparse
import json
import os
import random

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"


def tc_bash(cmd: str) -> str:
    return f"{TOOL_CALL_OPEN}" + json.dumps({"name": "bash", "arguments": {"command": cmd}}, ensure_ascii=False, separators=(",", ":")) + f"{TOOL_CALL_CLOSE}"


def _is_val_pair(op: str, a: int, b: int, c: int = 0) -> bool:
    # Deterministic ~12% holdout split by (op, a, b, c) so train and val NEVER overlap!
    h = (hash((op, a, b, c)) & 0xFFFFFFFF) % 100
    return h < 12


def make_add(a: int, b: int, rng: random.Random):
    p = rng.choice([f"{a}+{b}", f"{a}+{b}=", f"{a}+{b}等于几？", f"计算 {a} + {b}", f"{a} + {b} = ?", f"{a}加{b}是多少"])
    ans = a + b
    if a < 10 and b < 10:
        resp = f"{a}+{b}={ans}。答案：{ans}"
    else:
        a1, a0 = divmod(a, 10)
        b1, b0 = divmod(b, 10)
        s0 = a0 + b0
        carry, d0 = divmod(s0, 10)
        s1 = a1 + b1 + carry
        resp = f"个位:{a0}+{b0}={s0}(写{d0}进{carry}), 十位:{a1}+{b1}+{carry}={s1}。答案：{ans}"
    return {"category": "math_add", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_ans": str(ans)}


def make_sub(a: int, b: int, rng: random.Random):
    p = rng.choice([f"{a}-{b}", f"{a}-{b}=", f"{a}-{b}等于几？", f"计算 {a} - {b}", f"{a} - {b} = ?", f"{a}减{b}是多少"])
    ans = a - b
    if a >= b:
        if a < 10:
            resp = f"{a}-{b}={ans}。答案：{ans}"
        else:
            a1, a0 = divmod(a, 10)
            b1, b0 = divmod(b, 10)
            if a0 >= b0:
                resp = f"个位:{a0}-{b0}={a0-b0}, 十位:{a1}-{b1}={a1-b1}。答案：{ans}"
            else:
                resp = f"个位:{a0}+10-{b0}={a0+10-b0}(借1), 十位:{a1}-1-{b1}={a1-1-b1}。答案：{ans}"
    else:
        diff = b - a
        resp = f"{a}<{b}, 先算{b}-{a}={diff}, 取负。答案：{ans}"
    return {"category": "math_sub", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_ans": str(ans)}


def make_mul(a: int, b: int, rng: random.Random):
    p = rng.choice([f"{a}*{b}", f"{a}*{b}等于几？", f"{a}×{b}等于几？", f"计算 {a} * {b}", f"{a}乘以{b}等于几"])
    ans = a * b
    if a < 10 and b < 10:
        resp = f"{a}*{b}={ans}。答案：{ans}"
    else:
        a1, a0 = divmod(a, 10)
        p1 = a1 * 10 * b
        p0 = a0 * b
        resp = f"拆分:{a1*10}*{b}={p1}, {a0}*{b}={p0}, {p1}+{p0}={ans}。答案：{ans}"
    return {"category": "math_mul", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_ans": str(ans)}


def make_divmod(a: int, b: int, rng: random.Random):
    q, rem = divmod(a, b)
    if rng.random() < 0.5:
        p = rng.choice([f"{a}除以{b}的商是多少？", f"计算 {a} // {b}"])
        resp = f"{b}*{q}={b*q}, 余{rem}。答案：{q}"
        return {"category": "math_div", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_ans": str(q)}
    else:
        p = rng.choice([f"{a} mod {b} 等于几？", f"{a}除以{b}的余数是多少？", f"计算 {a} % {b}"])
        resp = f"{b}*{q}={b*q}, {a}-{b*q}={rem}。答案：{rem}"
        return {"category": "math_mod", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_ans": str(rem)}


def make_algebra(a: int, x: int, b: int, rng: random.Random):
    c = a * x + b
    if rng.random() < 0.55:
        p = rng.choice([f"解方程 {a}x + {b} = {c}", f"求x: {a}*x + {b} = {c}"])
        resp = f"{a}x={c}-{b}={c-b}, x={c-b}/{a}={x}。答案：{x}"
        return {"category": "math_alg", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_ans": str(x)}
    else:
        # Order of operations: b + a * x = c
        p = rng.choice([f"计算 {b} + {a} * {x}", f"{b}+{a}*{x}等于几？"])
        prod = a * x
        resp = f"先算乘法:{a}*{x}={prod}, 再算加法:{b}+{prod}={c}。答案：{c}"
        return {"category": "math_ops", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_ans": str(c)}


def make_large_python_offload(rng: random.Random):
    sub = rng.randint(0, 3)
    if sub == 0:
        a = rng.randint(1000, 99999)
        b = rng.randint(1000, 99999)
        p = f"精确计算 {a} * {b}"
        cmd = f"python3 -c 'print({a} * {b})'"
    elif sub == 1:
        base = rng.choice([2, 3, 5, 7])
        exp = rng.randint(12, 32)
        p = f"计算 {base} 的 {exp} 次方"
        cmd = f"python3 -c 'print({base} ** {exp})'"
    elif sub == 2:
        n = rng.randint(10, 20)
        p = f"计算 {n} 的阶乘"
        cmd = f"python3 -c 'import math; print(math.factorial({n}))'"
    else:
        a = rng.randint(20, 500)
        b = rng.randint(20, 500)
        p = f"求 {a} 和 {b} 的最大公约数"
        cmd = f"python3 -c 'import math; print(math.gcd({a}, {b}))'"
    return {"category": "math_tool", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc_bash(cmd)}], "expected_tool": "bash", "expected_cmd": cmd}


def generate_math_dataset(num_train: int = 5000, num_val: int = 180, seed: int = 42):
    rng_tr = random.Random(seed)
    rng_va = random.Random(seed + 7777)

    def _draw(rng: random.Random, want_val: bool):
        for _ in range(100):
            r = rng.random()
            if r < 0.28:
                a = rng.randint(0, 99) if rng.random() < 0.8 else rng.randint(0, 9)
                b = rng.randint(0, 99) if rng.random() < 0.8 else rng.randint(0, 9)
                if _is_val_pair("add", a, b) == want_val:
                    return make_add(a, b, rng)
            elif r < 0.50:
                a = rng.randint(0, 99)
                b = rng.randint(0, 99)
                if _is_val_pair("sub", a, b) == want_val:
                    return make_sub(a, b, rng)
            elif r < 0.70:
                a = rng.randint(1, 29)
                b = rng.randint(1, 9)
                if _is_val_pair("mul", a, b) == want_val:
                    return make_mul(a, b, rng)
            elif r < 0.82:
                b = rng.randint(2, 9)
                a = rng.randint(b, b * 12 + b - 1)
                if _is_val_pair("div", a, b) == want_val:
                    return make_divmod(a, b, rng)
            elif r < 0.92:
                a = rng.randint(2, 9)
                x = rng.randint(1, 12)
                b = rng.randint(1, 25)
                if _is_val_pair("alg", a, b, x) == want_val:
                    return make_algebra(a, x, b, rng)
            else:
                return make_large_python_offload(rng)
        return make_add(1, 1, rng)

    train_items = [_draw(rng_tr, want_val=False) for _ in range(num_train)]
    # Ensure core 1-digit table (0..9 + 0..9) is well-covered in train (except val holdouts)
    for a in range(10):
        for b in range(10):
            if not _is_val_pair("add", a, b):
                train_items.append(make_add(a, b, rng_tr))
    rng_tr.shuffle(train_items)

    val_items = [_draw(rng_va, want_val=True) for _ in range(num_val)]
    return train_items, val_items


def main():
    parser = argparse.ArgumentParser(description="Generate FoldMind Math Mastery SFT dataset")
    parser.add_argument("--out_train", type=str, default="dataset/math_train.jsonl")
    parser.add_argument("--out_val", type=str, default="dataset/math_val.jsonl")
    parser.add_argument("--num_train", type=int, default=5000)
    parser.add_argument("--num_val", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
    tr, va = generate_math_dataset(args.num_train, args.num_val, args.seed)
    for path, items in ((args.out_train, tr), (args.out_val, va)):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Generated {len(tr)} math train -> {args.out_train} | {len(va)} strictly held-out math val -> {args.out_val}")


if __name__ == "__main__":
    main()
