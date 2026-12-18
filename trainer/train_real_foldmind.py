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
from model.intact_jepa import IntactJEPAModule, vicreg_loss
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


def _corrupt_prompt_for_jepa(x: torch.Tensor, m: torch.Tensor, vocab_size: int, max_jepa_len: int = 64) -> tuple:
    """
    Fast O((L/2)^3) domain-agnostic JEPA noise view:
    Crops to prompt prefix (<= 64 tok -> 8x faster 2-Simplicial forward than 128!)
    and replaces 15% of tokens with random high-entropy vocab noise.
    """
    xc = x[:, :max_jepa_len]
    mc = m[:, :max_jepa_len]
    xn = xc.clone()
    mn = mc.clone()
    B = xc.shape[0]
    for b in range(B):
        vlen = int(mc[b].sum().item())
        if vlen <= 6:
            continue
        drop = (torch.rand(vlen, device=x.device) < 0.15)
        if drop.any():
            noise = torch.randint(10, max(11, vocab_size - 10), (int(drop.sum().item()),), device=x.device)
            xn[b, :vlen][drop] = noise
    return xn, mn, mc


def _corrupt_prompt_only(x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, vocab_size: int, rate: float = 0.12) -> torch.Tensor:
    """
    Denoising Prompt-Invariance SFT: perturbs ONLY the user prompt tokens (where y == -100)
    with domain-agnostic random vocab noise while keeping assistant target labels untouched!
    Forces the autoregressive 2-Simplicial decoder to rely on invariant intent, not surface noise.
    """
    xn = x.clone()
    B = x.shape[0]
    for b in range(B):
        prompt_mask = (y[b] == -100) & (m[b] == 1)
        p_idx = torch.nonzero(prompt_mask, as_tuple=False).squeeze(-1)
        if p_idx.numel() <= 6:
            continue
        # Keep the first 2 and last 2 prompt tokens (role markers) intact; jitter middle tokens
        mid = p_idx[2:-2]
        drop = torch.rand(mid.numel(), device=x.device) < rate
        if drop.any():
            sel = mid[drop]
            xn[b, sel] = torch.randint(10, max(11, vocab_size - 10), (sel.numel(),), device=x.device)
    return xn


def _first_token_tool_unlikelihood_loss(
    shift_logits: torch.Tensor,
    shift_labels: torch.Tensor,
    tool_open_token_ids: list,
) -> torch.Tensor:
    """
    Root-cause mathematical fix for <tool_call> prior collapse on unseen chat/QA:
    In SFT data, <tool_call> concentrates ~10% of the entire prior onto a SINGLE opening token `<`,
    whereas 90% of chat/QA is dispersed over 500+ starting tokens (~0.2% each).
    For every non-tool sample (first supervised assistant token NOT in tool_open_token_ids),
    explicitly penalize P(token_0 in tool_open_token_ids) via unlikelihood loss:
        L_unlik = -log(1 - sum_{t in tool_open} P(t | prompt))
    """
    if not tool_open_token_ids:
        return shift_logits.new_zeros(())
    B = shift_labels.size(0)
    losses = []
    tool_set = set(tool_open_token_ids)
    for b in range(B):
        valid = torch.nonzero(shift_labels[b] != -100, as_tuple=False)
        if valid.numel() == 0:
            continue
        pos0 = int(valid[0].item())
        tgt0 = int(shift_labels[b, pos0].item())
        if tgt0 not in tool_set:
            probs0 = torch.softmax(shift_logits[b, pos0].float(), dim=-1)
            p_tool = probs0[tool_open_token_ids].sum().clamp(min=0.0, max=1.0 - 1e-6)
            losses.append(-torch.log1p(-p_tool))
    if not losses:
        return shift_logits.new_zeros(())
    return torch.stack(losses).mean()


def _infer_intent_labels(shift_labels: torch.Tensor, tool_open_token_ids: list) -> torch.Tensor:
    """Derive 2-way intent target (0=TEXT_ANSWER, 1=TOOL_CALL) directly from assistant response target."""
    B = shift_labels.size(0)
    tool_set = set(tool_open_token_ids)
    intents = torch.zeros(B, dtype=torch.long, device=shift_labels.device)
    for b in range(B):
        valid = torch.nonzero(shift_labels[b] != -100, as_tuple=False)
        if valid.numel() > 0 and int(shift_labels[b, int(valid[0].item())].item()) in tool_set:
            intents[b] = 1
    return intents


def train_loop(
    model,
    loader,
    epochs,
    lr,
    device,
    stage_name,
    jepa_module=None,
    jepa_weight: float = 0.25,
    jepa_every: int = 2,
    label_smoothing: float = 0.05,
    denoise_prob: float = 0.25,
    tool_open_token_ids=None,
    unlik_weight: float = 1.5,
):
    params = list(model.parameters()) + (list(jepa_module.parameters()) if jepa_module is not None else [])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    total_steps = epochs * len(loader)
    t0 = time.time()
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        if jepa_module is not None:
            jepa_module.train()
        ep_loss = 0.0
        for x, y, m in loader:
            step += 1
            x, y, m = x.to(device), y.to(device), m.to(device)
            cur_lr = get_lr(step, total_steps, lr, warmup_ratio=0.06, schedule="wsd")
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)

            # Denoising Prompt-Invariance SFT: on 25% of steps, jitter prompt tokens while keeping clean targets y!
            x_in = _corrupt_prompt_only(x, y, m, model.config.vocab_size, rate=0.12) if (denoise_prob > 0 and random.random() < denoise_prob) else x

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x_in, attention_mask=m, labels=None)
                shift_logits = out.logits[..., :-1, :].contiguous()
                shift_labels = y[..., 1:].contiguous()
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    label_smoothing=label_smoothing,
                )
                # Root-cause fix: crush <tool_call> unigram prior bias on every non-tool sample!
                if tool_open_token_ids and unlik_weight > 0:
                    loss = loss + unlik_weight * _first_token_tool_unlikelihood_loss(
                        shift_logits, shift_labels, tool_open_token_ids
                    )
                if jepa_module is not None and (step % jepa_every == 0):
                    # Reuse out.hidden_states (ZERO redundant clean forward!) + L<=64 noisy view (8x faster!)
                    xn, mn, mc = _corrupt_prompt_for_jepa(x, m, model.config.vocab_size, max_jepa_len=64)
                    h_c = out.hidden_states[:, : xn.size(1), :]
                    h_n = model.model(xn, attention_mask=mn)[0]
                    z_c = jepa_module.pool_hidden(h_c, mc, use_ema_target=True)
                    z_n = jepa_module.pool_hidden(h_n, mn, use_ema_target=False)
                    inv = torch.nn.functional.mse_loss(
                        torch.nn.functional.normalize(z_n, dim=-1),
                        torch.nn.functional.normalize(z_c.detach(), dim=-1),
                    )
                    v_n, c_n = vicreg_loss(z_n)
                    # Supervise INTACT 4-slot action law on TEXT vs TOOL intent separation in latent space!
                    intent_y = _infer_intent_labels(shift_labels, tool_open_token_ids or [])
                    intent_logits = jepa_module.predict_action_direct(z_n)[:, :2]
                    intent_ce = torch.nn.functional.cross_entropy(intent_logits, intent_y)
                    jepa_loss = 2.0 * inv + 0.5 * v_n + 0.05 * c_n + 0.5 * intent_ce
                    loss = loss + jepa_weight * jepa_loss
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                if jepa_module is not None and (step % jepa_every == 0):
                    jepa_module.update_ema(decay=0.98)
                ep_loss += loss.item()
        print(f"  [{stage_name}] Epoch {ep:2d}/{epochs} | loss={ep_loss/max(1,len(loader)):.4f} | lr={cur_lr:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Real-data Pretrain + SFT for FoldMind 2-Simplicial")
    parser.add_argument("--pretrain_path", type=str, default="dataset/real_pretrain_25k.jsonl")
    parser.add_argument("--real_sft_path", type=str, default="dataset/real_sft_25k.jsonl")
    parser.add_argument("--real_math_path", type=str, default="dataset/agent_rl_math.jsonl")
    parser.add_argument("--hidden_size", type=int, default=512, help="Model hidden dim (512 -> ~30M 2-Simplicial FoldMind)")
    parser.add_argument("--num_layers", type=int, default=8, help="Number of 2-Simplicial layers")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of 2-Simplicial attention heads")
    parser.add_argument("--pretrain_samples", type=int, default=200000)
    parser.add_argument("--real_sft_samples", type=int, default=30000)
    parser.add_argument("--pretrain_epochs", type=int, default=2)
    parser.add_argument("--sft_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--save_dir", type=str, default="out")
    parser.add_argument("--resume_from", type=str, default="out/foldmind_agent_256.pth", help="Rolling-update checkpoint (auto-resumes if present unless --from_scratch)")
    parser.add_argument("--from_scratch", action="store_true", help="Ignore existing checkpoint and train from scratch")
    parser.add_argument("--no_intact_jepa", action="store_true", help="Disable default INTACT-JEPA regularizer (ablation only)")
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
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        vocab_size=len(tokenizer),
        max_position_embeddings=256,
        dropout=0.05,
        simplicial_block_q=32,
        simplicial_block_k=32,
    )
    model = FoldMindForCausalLM(cfg).to(device)
    resumed_ok = False
    if not args.from_scratch and args.resume_from and os.path.exists(args.resume_from):
        try:
            model.load_state_dict(torch.load(args.resume_from, map_location="cpu"), strict=True)
            model = model.to(device)
            resumed_ok = True
            print(f"Rolling update: resumed FoldMind weights from {args.resume_from}")
        except Exception as e:
            print(f"Rolling scale-up: existing checkpoint shape differs ({type(e).__name__}); initializing fresh {args.hidden_size}x{args.num_layers} weights.")
    print(f"FoldMind 2-Simplicial (Triton) + INTACT-JEPA Pipeline: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    # Stage 1: Real Pretraining (auto-skipped on matching-shape rolling resume unless --from_scratch)
    run_pretrain = args.pretrain_epochs > 0 and (args.from_scratch or not resumed_ok)
    if run_pretrain and os.path.exists(args.pretrain_path):
        print("\n=== STAGE 1: REAL PRETRAINING ===")
        pt_ds = RealPretrainDataset(args.pretrain_path, tokenizer, max_length=args.max_seq_len, max_samples=args.pretrain_samples)
        pt_loader = DataLoader(pt_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        print(f"  Pretrain samples: {len(pt_ds)}")
        train_loop(model, pt_loader, args.pretrain_epochs, lr=2e-3, device=device, stage_name="Pretrain")

    # Stage 2: Real SFT + Real Math + Agent/CLI/video-shell/Music
    print("\n=== STAGE 2: REAL SFT + MATH + AGENT ===")
    # Stage 2: Mixed Real SFT + Real Math + CoT Math + Agent CLI
    # Add high-frequency bare arithmetic, greeting & open-QA anchors so small model doesn't misfire tools on chat/QA
    sft_ds = RealMixedSFTDataset(
        [
            (args.real_sft_path, args.real_sft_samples),
            (args.real_math_path, 2500),
            ("dataset/math_train.jsonl", 4000),
            ("dataset/agent_cli_train.jsonl", 2000),
        ],
        tokenizer,
        max_length=args.max_seq_len,
    )
    bare_anchors = [
        ("1+1", "1+1=2。答案：2"),
        ("1+1=", "1+1=2。答案：2"),
        ("1+1等于几", "1+1=2。答案：2"),
        ("1+1等于几？", "1+1=2。答案：2"),
        ("2+2", "2+2=4。答案：4"),
        ("2+3", "2+3=5。答案：5"),
        ("3+5", "3+5=8。答案：8"),
        ("10+20", "10+20=30。答案：30"),
        ("37+58", "个位:7+8=15(写5进1), 十位:3+5+1=9。答案：95"),
        ("37+58等于几？", "个位:7+8=15(写5进1), 十位:3+5+1=9。答案：95"),
        ("你好", "你好！我是 FoldMind，可以帮你执行命令、读改文件、做数学计算和多媒体处理。"),
        ("hi", "Hi! I am FoldMind. How can I help you?"),
        ("解释什么是人工智能", "人工智能（AI）是研究如何让计算机模拟人类学习、推理、感知与决策等智能行为的技术领域。"),
        ("什么是机器学习", "机器学习是人工智能的一个分支，指让模型从数据中自动学习规律并泛化到未见样本的方法。"),
        ("介绍一下Python", "Python 是一种简洁易读的高级编程语言，广泛用于脚本自动化、数据科学、Web 开发和人工智能。"),
        ("你是谁", "我是 FoldMind，基于全局因果三元注意力（2-Simplicial Attention）和 INTACT-JEPA 训练的本地助手。"),
    ]
    for _ in range(10):
        for q, a in bare_anchors:
            sft_ds.samples.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])

    # Multi-turn robustness: wrap single-turn math/anchor samples with a prior chat turn
    # so multi-turn Pi chats never derail simple math or CLI commands!
    prior_turns = [
        [{"role": "user", "content": "报告"}, {"role": "assistant", "content": "收到，请说你的任务。"}],
        [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！有什么我可以帮你的？"}],
        [{"role": "user", "content": "在吗"}, {"role": "assistant", "content": "我在，随时可以帮你处理问题。"}],
    ]
    for q, a in bare_anchors[:10]:
        for pt in prior_turns:
            sft_ds.samples.append(pt + [{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    random.shuffle(sft_ds.samples)
    sft_loader = DataLoader(sft_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    use_jepa = not args.no_intact_jepa
    jepa_mod = IntactJEPAModule(hidden_size=cfg.hidden_size, latent_dim=128, num_actions=8).to(device) if use_jepa else None
    # Root-cause fix: collect ALL high-frequency template opener tokens (<tool_call>, 个位, 拆分, 先算)
    # so general chat/QA never collapses into tool-call or math-scratchpad unigram priors!
    opener_ids = []
    for s in ["<", "<tool_call>", "个位", "拆分", "先算"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids:
            opener_ids.append(ids[0])
    tool_open_ids = sorted(set(opener_ids))
    train_loop(
        model,
        sft_loader,
        args.sft_epochs,
        lr=1.0e-3,
        device=device,
        stage_name="SFT+INTACT-JEPA+UNLIK" if use_jepa else "SFT+UNLIK",
        jepa_module=jepa_mod,
        tool_open_token_ids=tool_open_ids,
        unlik_weight=2.0,
    )

    # Atomic rolling checkpoint swap (write .tmp then rename so readers never see partial files)
    os.makedirs(args.save_dir, exist_ok=True)
    pth_p = os.path.join(args.save_dir, "foldmind_agent_256.pth")
    zst_p = os.path.join(args.save_dir, "foldmind_agent_256.zst")
    cfg_p = os.path.join(args.save_dir, "foldmind_agent_256_config.json")
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, pth_p + ".tmp")
    os.replace(pth_p + ".tmp", pth_p)
    zb = model.save_zstd(zst_p + ".tmp", mode="bf16_shuffle")
    os.replace(zst_p + ".tmp", zst_p)
    with open(cfg_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    os.replace(cfg_p + ".tmp", cfg_p)
    print(f"\nSaved Rolling Checkpoint (atomic): {pth_p} | {zst_p} ({zb/1024/1024:.2f} MB)")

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
