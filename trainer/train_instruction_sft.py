"""
Supervised Fine-Tuning (SFT) entrypoint teaching FoldMind (2-Simplicial Attention)
to autonomously choose between compact Instructional Decoding and plain text output.

Reports autonomous model selection metrics separately on:
  - Positive compressible prompts (long_repeat, ref_copy, map_template, mixed_tail)
  - Negative prompts (short repeats & non-repetitive prose -> must emit plain text)
"""
import argparse
import json
import os
import sys
import time
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from model.instruction_decoding import BufferRegistry, ExecutionBudget, INST_BEGIN, INST_END
from trainer.trainer_utils import get_lr, setup_seed


class InstructionSFTDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        prompt_str = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        resp_str = f"{item['response']}{self.tokenizer.eos_token}"

        p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        r_ids = self.tokenizer.encode(resp_str, add_special_tokens=False)
        full_ids = (p_ids + r_ids)[: self.max_length]
        prompt_len = min(len(p_ids), len(full_ids))

        pad_len = self.max_length - len(full_ids)
        input_ids = full_ids + [self.tokenizer.pad_token_id] * pad_len
        labels = [-100] * prompt_len + full_ids[prompt_len:] + [-100] * pad_len
        attn_mask = [1] * len(full_ids) + [0] * pad_len

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
        )


def evaluate_autonomous_selection(model, tokenizer, val_path: str, device, max_new_tokens: int = 96):
    """
    Evaluate unconstrained autonomous model selection (NO forced tokens / NO grammar override).
    """
    model.eval()
    with open(val_path, "r", encoding="utf-8") as f:
        val_items = [json.loads(line) for line in f if line.strip()]

    # Register sample buffers/tables so valid generated REF/MAP programs actually execute!
    reg = BufferRegistry()
    reg.register_bytes("in_0", ("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" * 8).encode("utf-8"))
    reg.register_table("rows_0", [{"name": f"user_{i}", "score": str(90 + i)} for i in range(10)])

    pos_total = pos_emitted = pos_valid_exec = 0
    neg_total = neg_plain_ok = 0

    for item in val_items:
        prompt_str = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        inp = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
        stats = {}
        try:
            chunks = list(
                model.generate_stream(
                    inputs=inp["input_ids"],
                    tokenizer=tokenizer,
                    attention_mask=inp["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    registry=reg,
                    budget=ExecutionBudget(),
                    stream_mode="text",
                    stats=stats,
                )
            )
            valid_exec = True
        except Exception:
            chunks = []
            valid_exec = False

        used_inst = len(stats.get("programs_executed", [])) > 0
        if item["expect_inst"]:
            pos_total += 1
            if used_inst:
                pos_emitted += 1
                if valid_exec:
                    pos_valid_exec += 1
        else:
            neg_total += 1
            if not used_inst and valid_exec:
                neg_plain_ok += 1

    return {
        "pos_total": pos_total,
        "pos_inst_rate": pos_emitted / max(1, pos_total),
        "pos_valid_exec_rate": pos_valid_exec / max(1, pos_total),
        "neg_total": neg_total,
        "neg_plain_rate": neg_plain_ok / max(1, neg_total),
    }


def main():
    parser = argparse.ArgumentParser(description="FoldMind Instructional Decoding SFT")
    parser.add_argument("--train_path", type=str, default="dataset/inst_sft_train.jsonl")
    parser.add_argument("--val_path", type=str, default="dataset/inst_sft_val.jsonl")
    parser.add_argument("--save_path", type=str, default="out/foldmind_inst_sft.pth")
    parser.add_argument("--hidden_size", type=int, default=192)
    parser.add_argument("--num_hidden_layers", type=int, default=3)
    parser.add_argument("--num_attention_heads", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("model")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    train_ds = InstructionSFTDataset(args.train_path, tokenizer, max_length=args.max_seq_len)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    cfg = FoldMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        vocab_size=len(tokenizer),
        max_position_embeddings=max(256, args.max_seq_len),
        simplicial_block_q=16,
        simplicial_block_k=16,
    )
    model = FoldMindForCausalLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(loader)

    t0 = time.time()
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y, m in loader:
            step += 1
            x, y, m = x.to(device), y.to(device), m.to(device)
            cur_lr = get_lr(step, total_steps, args.lr, warmup_ratio=0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(x, attention_mask=m, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item()
        if ep in (1, args.epochs // 2, args.epochs):
            print(f"  Epoch {ep:2d}/{args.epochs} | train_loss={ep_loss / len(loader):.4f} | elapsed={time.time() - t0:.1f}s")

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, args.save_path)
    print(f"Saved SFT weights -> {args.save_path}")

    metrics = evaluate_autonomous_selection(model, tokenizer, args.val_path, device)
    print(
        f"[Autonomous Selection Eval] "
        f"Compressible(pos={metrics['pos_total']}): inst_emit={metrics['pos_inst_rate']*100:.1f}%, "
        f"valid_exec={metrics['pos_valid_exec_rate']*100:.1f}% | "
        f"Negative(neg={metrics['neg_total']}): plain_text_ok={metrics['neg_plain_rate']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
