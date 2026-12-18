"""
Fine-tune FoldMind 2-Simplicial Agent on Math Mastery + CLI/Agent Replay Mix
(prevents catastrophic forgetting of CLI, video-shell, SVG, image, music, and safety!).

Evaluates strictly on UNSEEN held-out math pairs (by category: add, sub, mul, div/mod,
algebra/order-of-ops, large Python offload) and reports honest per-category accuracy.
"""
import argparse
import json
import os
import re
import sys
import time
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from trainer.train_agent_sft import format_chat_prompt, parse_tool_call
from trainer.trainer_utils import get_lr, setup_seed

ANS_RE = re.compile(r"答案[：:]\s*(-?\d+)")


class MixedMathAgentDataset(Dataset):
    def __init__(self, math_path: str, agent_path: str, tokenizer, max_length: int = 128, agent_replay: int = 1600):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(math_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))
        if agent_path and os.path.exists(agent_path):
            with open(agent_path, "r", encoding="utf-8") as f:
                agent_items = [json.loads(l) for l in f if l.strip()]
            # Replay CLI/Draw/video-shell/Music/Safety samples to prevent forgetting
            # Filter out old arithmetic samples from agent_items so CoT math format is consistent
            agent_clean = [it for it in agent_items if not (it["category"] == "negative_direct" and "等于几" in it["messages"][0]["content"])]
            self.samples.extend(agent_clean[:agent_replay])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        prompt_str, resp_str = format_chat_prompt(item["messages"], include_last_assistant=False)
        resp_str = resp_str + self.tokenizer.eos_token

        p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        r_ids = self.tokenizer.encode(resp_str, add_special_tokens=False)
        full_ids = (p_ids + r_ids)[: self.max_length]
        p_len = min(len(p_ids), len(full_ids))

        pad_len = self.max_length - len(full_ids)
        input_ids = full_ids + [self.tokenizer.pad_token_id] * pad_len
        labels = [-100] * p_len + full_ids[p_len:] + [-100] * pad_len
        attn_mask = [1] * len(full_ids) + [0] * pad_len
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
        )


@torch.no_grad()
def evaluate_math_heldout(model, tokenizer, val_path: str, device, max_new_tokens: int = 72):
    model.eval()
    with open(val_path, "r", encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]

    by_cat = {}
    sample_fails = []
    for item in items:
        cat = item["category"]
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][1] += 1

        prompt_str, _ = format_chat_prompt(item["messages"], include_last_assistant=False)
        inp = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
        gen = model.generate(
            inputs=inp["input_ids"],
            attention_mask=inp["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        out_ids = gen[0][inp["input_ids"].shape[1] :].tolist()
        if tokenizer.eos_token_id in out_ids:
            out_ids = out_ids[: out_ids.index(tokenizer.eos_token_id)]
        pred = tokenizer.decode(out_ids, skip_special_tokens=False).strip()

        ok = False
        if cat == "math_tool":
            parsed, valid = parse_tool_call(pred)
            ok = valid and parsed["name"] == "bash" and "python3 -c" in parsed["arguments"].get("command", "")
        else:
            m = ANS_RE.search(pred)
            if m and m.group(1) == item["expected_ans"]:
                ok = True
        if ok:
            by_cat[cat][0] += 1
        elif len(sample_fails) < 8:
            sample_fails.append((cat, item["messages"][0]["content"], item.get("expected_ans", "tool"), pred[:80]))

    return by_cat, sample_fails


def main():
    parser = argparse.ArgumentParser(description="FoldMind Math Mastery SFT")
    parser.add_argument("--math_train", type=str, default="dataset/math_train.jsonl")
    parser.add_argument("--math_val", type=str, default="dataset/math_val.jsonl")
    parser.add_argument("--agent_replay", type=str, default="dataset/agent_cli_train.jsonl")
    parser.add_argument("--from_ckpt", type=str, default="out/foldmind_agent_256.pth")
    parser.add_argument("--save_dir", type=str, default="out")
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained("model")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    cfg_path = os.path.join(args.save_dir, "foldmind_agent_256_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = FoldMindConfig(**json.load(f))
    cfg.dropout = 0.05

    model = FoldMindForCausalLM(cfg).to(device)
    if args.from_ckpt and os.path.exists(args.from_ckpt):
        model.load_state_dict(torch.load(args.from_ckpt, map_location=device), strict=True)
        print(f"Loaded base agent checkpoint: {args.from_ckpt}")

    ds = MixedMathAgentDataset(args.math_train, args.agent_replay, tokenizer, max_length=args.max_seq_len, agent_replay=1200)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    print(f"Math+Agent Mix Dataset: {len(ds)} samples | epochs={args.epochs} | device={device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    total_steps = args.epochs * len(loader)
    t0 = time.time()
    step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y, m in loader:
            step += 1
            x, y, m = x.to(device), y.to(device), m.to(device)
            cur_lr = get_lr(step, total_steps, args.lr, warmup_ratio=0.06, schedule="wsd")
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(x, attention_mask=m, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item()
        print(f"  Epoch {ep:2d}/{args.epochs} | loss={ep_loss/len(loader):.4f} | lr={cur_lr:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

    pth_path = os.path.join(args.save_dir, "foldmind_agent_256.pth")
    zst_path = os.path.join(args.save_dir, "foldmind_agent_256.zst")
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, pth_path)
    zst_bytes = model.save_zstd(zst_path, mode="bf16_shuffle")
    print(f"Updated agent checkpoints: {pth_path} | {zst_path} ({zst_bytes/1024/1024:.2f} MB)")

    by_cat, fails = evaluate_math_heldout(model, tokenizer, args.math_val, device)
    print("\n=== HELD-OUT UNSEEN MATH EVALUATION (STRICT PAIR HOLDOUT) ===")
    tot_ok = tot_n = 0
    for cat in sorted(by_cat.keys()):
        ok, n = by_cat[cat]
        tot_ok += ok
        tot_n += n
        print(f"  {cat:12s}: {ok:3d}/{n:3d} ({ok/max(1,n)*100:5.1f}%)")
    print(f"  {'OVERALL':12s}: {tot_ok:3d}/{tot_n:3d} ({tot_ok/max(1,tot_n)*100:5.1f}%)")
    if fails:
        print("  Sample failures:")
        for fl in fails:
            print("   ", fl)


if __name__ == "__main__":
    main()
