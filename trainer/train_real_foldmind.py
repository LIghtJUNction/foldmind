"""
Real-Data Pretrain + Multi-Domain SFT Pipeline for FoldMind (2-Simplicial Attention).

Stage 1 (Pretrain): Trains on real Chinese/English pretraining corpus (`dataset/real_pretrain_25k.jsonl`).
Stage 2 (SFT):      Fine-tunes on a balanced mix of:
                      - Real Chinese/English conversations (`dataset/real_sft_25k.jsonl`)
                      - Real math reasoning (`dataset/agent_rl_math.jsonl`)
                      - CoT arithmetic (`dataset/math_train.jsonl`)
                      - CLI / Draw / Image / video-shell / Music / Safety (`dataset/agent_cli_train.jsonl`)
Saves to `out/foldmind_agent_256.pth` & `out/foldmind_agent_256.zst` so `./scripts/launch_pi_foldmind.sh`
serves the real-data trained checkpoint directly!
"""
import argparse
import json
import os
import random
import sys
import time
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from trainer.train_agent_sft import format_chat_prompt
from trainer.train_math_sft import evaluate_math_heldout
from trainer.trainer_utils import get_lr, setup_seed


class RealPretrainDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 128, max_samples: int = 12000):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = []
        with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(self.texts) >= max_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("content") or ""
                    if txt:
                        self.texts.append(txt)
                except Exception:
                    continue

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = self.tokenizer.encode(self.texts[idx], add_special_tokens=False)[: self.max_length]
        if not ids:
            ids = [self.tokenizer.bos_token_id or 1]
        pad_n = self.max_length - len(ids)
        input_ids = ids + [self.tokenizer.pad_token_id] * pad_n
        labels = ids + [-100] * pad_n
        attn_mask = [1] * len(ids) + [0] * pad_n
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
        )


def _extract_messages(obj: dict):
    """Normalize MiniMind `conversations` or OpenAI `messages` schema into list[{role, content}]."""
    raw = obj.get("messages") or obj.get("conversations")
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    msgs = []
    for m in raw:
        role = m.get("role") or m.get("from")
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"
        elif role in ("system", "developer"):
            continue
        elif role == "tool":
            role = "tool"
        else:
            continue
        content = m.get("content") or m.get("value") or ""
        if role == "assistant" and not (isinstance(content, str) and content.strip()):
            gt = obj.get("gt")
            if isinstance(gt, list) and gt:
                content = ", ".join(str(x) for x in gt)
            elif isinstance(gt, str) and gt.strip():
                content = gt.strip()
        if isinstance(content, str) and content.strip():
            msgs.append({"role": role, "content": content.strip()})
    if len(msgs) >= 2 and msgs[-1]["role"] == "assistant":
        return msgs
    return None


class RealMixedSFTDataset(Dataset):
    def __init__(self, sources: list[tuple[str, int]], tokenizer, max_length: int = 144, seed: int = 42):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        rng = random.Random(seed)

        for path, cap in sources:
            if not path or not os.path.exists(path):
                continue
            loaded = []
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if len(loaded) >= cap * 2:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msgs = _extract_messages(json.loads(line))
                        if msgs:
                            loaded.append(msgs)
                    except Exception:
                        continue
            if len(loaded) > cap:
                loaded = rng.sample(loaded, cap)
            print(f"  Loaded {len(loaded):5d} SFT conversations from {path}", flush=True)
            self.samples.extend(loaded)

        # Add natural short greetings/casual chat so "hi", "hello", "nih", "你好", "???" never misfire tools!
        casual = [
            ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hi! I am FoldMind. How can I help you?"}]),
            ([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "Hello! How can I assist you today?"}]),
            ([{"role": "user", "content": "hey"}, {"role": "assistant", "content": "Hey! What would you like to do?"}]),
            ([{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！我是 FoldMind，有什么我可以帮你的吗？"}]),
            ([{"role": "user", "content": "nih"}, {"role": "assistant", "content": "你好！请问有什么需要帮忙的？"}]),
            ([{"role": "user", "content": "???"}, {"role": "assistant", "content": "请问有什么问题吗？可以直接告诉我你想做的任务。"}]),
            ([{"role": "user", "content": "wtf"}, {"role": "assistant", "content": "抱歉让你不满意了，请告诉我具体哪里出问题，我来帮你处理。"}]),
        ]
        self.samples.extend(casual * 15)
        rng.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        msgs = self.samples[idx]
        prompt_str, resp_str = format_chat_prompt(msgs, include_last_assistant=False)
        resp_str = resp_str + self.tokenizer.eos_token

        p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        r_ids = self.tokenizer.encode(resp_str, add_special_tokens=False)
        # Ensure at least part of response fits
        max_p = max(24, self.max_length - min(len(r_ids), 72))
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        full_ids = (p_ids + r_ids)[: self.max_length]
        p_len = min(len(p_ids), len(full_ids))

        pad_n = self.max_length - len(full_ids)
        input_ids = full_ids + [self.tokenizer.pad_token_id] * pad_n
        labels = [-100] * p_len + full_ids[p_len:] + [-100] * pad_n
        attn_mask = [1] * len(full_ids) + [0] * pad_n
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
        )


def train_loop(model, loader, epochs, lr, device, stage_name):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    total_steps = epochs * len(loader)
    t0 = time.time()
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y, m in loader:
            step += 1
            x, y, m = x.to(device), y.to(device), m.to(device)
            cur_lr = get_lr(step, total_steps, lr, warmup_ratio=0.06, schedule="wsd")
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(x, attention_mask=m, labels=y).loss
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item()
        print(f"  [{stage_name}] Epoch {ep:2d}/{epochs} | loss={ep_loss/max(1,len(loader)):.4f} | lr={cur_lr:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Real-data Pretrain + SFT for FoldMind 2-Simplicial")
    parser.add_argument("--pretrain_path", type=str, default="dataset/real_pretrain_25k.jsonl")
    parser.add_argument("--real_sft_path", type=str, default="dataset/real_sft_25k.jsonl")
    parser.add_argument("--real_math_path", type=str, default="dataset/agent_rl_math.jsonl")
    parser.add_argument("--pretrain_samples", type=int, default=8000)
    parser.add_argument("--real_sft_samples", type=int, default=6000)
    parser.add_argument("--pretrain_epochs", type=int, default=2)
    parser.add_argument("--sft_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--save_dir", type=str, default="out")
    args = parser.parse_args()

    setup_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained("model")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    cfg = FoldMindConfig(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        vocab_size=len(tokenizer),
        max_position_embeddings=256,
        dropout=0.05,
        simplicial_block_q=32,
        simplicial_block_k=32,
    )
    model = FoldMindForCausalLM(cfg).to(device)
    print(f"FoldMind 2-Simplicial Real-Data Pipeline: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    # Stage 1: Real Pretraining
    if os.path.exists(args.pretrain_path):
        print("\n=== STAGE 1: REAL PRETRAINING ===")
        pt_ds = RealPretrainDataset(args.pretrain_path, tokenizer, max_length=args.max_seq_len, max_samples=args.pretrain_samples)
        pt_loader = DataLoader(pt_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        print(f"  Pretrain samples: {len(pt_ds)}")
        train_loop(model, pt_loader, args.pretrain_epochs, lr=2e-3, device=device, stage_name="Pretrain")

    # Stage 2: Real SFT + Real Math + Agent/CLI/video-shell/Music
    print("\n=== STAGE 2: REAL SFT + MATH + AGENT ===")
    sft_ds = RealMixedSFTDataset(
        [
            (args.real_sft_path, args.real_sft_samples),
            (args.real_math_path, 1500),
            ("dataset/math_train.jsonl", 2500),
            ("dataset/agent_cli_train.jsonl", 2000),
        ],
        tokenizer,
        max_length=args.max_seq_len,
    )
    sft_loader = DataLoader(sft_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    train_loop(model, sft_loader, args.sft_epochs, lr=1.5e-3, device=device, stage_name="SFT")

    os.makedirs(args.save_dir, exist_ok=True)
    pth_p = os.path.join(args.save_dir, "foldmind_agent_256.pth")
    zst_p = os.path.join(args.save_dir, "foldmind_agent_256.zst")
    cfg_p = os.path.join(args.save_dir, "foldmind_agent_256_config.json")
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, pth_p)
    zb = model.save_zstd(zst_p, mode="bf16_shuffle")
    with open(cfg_p, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    print(f"\nSaved Real-Data Checkpoint: {pth_p} | {zst_p} ({zb/1024/1024:.2f} MB)")

    # Quick honest open-chat & math probe
    print("\n=== HONEST LIVE PROBE (UNCONSTRAINED) ===")
    model.eval()
    for q in ["hi", "nih", "你好", "1+1等于几？", "37+58等于几？", "列出当前目录所有文件", "解释什么是人工智能"]:
        p_str, _ = format_chat_prompt([{"role": "user", "content": q}], include_last_assistant=True)
        inp = tokenizer(p_str, return_tensors="pt", add_special_tokens=False).to(device)
        gen = model.generate(inp["input_ids"], max_new_tokens=64, do_sample=False, eos_token_id=tokenizer.eos_token_id)
        out_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
        if tokenizer.eos_token_id in out_ids:
            out_ids = out_ids[:out_ids.index(tokenizer.eos_token_id)]
        print(f"  Q: {q:16s} -> {tokenizer.decode(out_ids, skip_special_tokens=False).strip()!r}")

    if os.path.exists("dataset/math_val.jsonl"):
        by_cat, _ = evaluate_math_heldout(model, tokenizer, "dataset/math_val.jsonl", device)
        tot_ok = sum(v[0] for v in by_cat.values())
        tot_n = sum(v[1] for v in by_cat.values())
        print(f"\nHeld-out Math Overall: {tot_ok}/{tot_n} ({tot_ok/max(1,tot_n)*100:.1f}%)")
        for c, (ok, n) in sorted(by_cat.items()):
            print(f"  {c:12s}: {ok:3d}/{n:3d} ({ok/max(1,n)*100:5.1f}%)")


if __name__ == "__main__":
    main()
