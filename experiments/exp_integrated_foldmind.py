"""
End-to-End Integrated NanoMind Verification & Benchmark:
Tests ALL integrated features working together inside MiniMindForCausalLM:
  1. Adaptive-Depth Looped Transformer (1+2x4+1)
  2. Load -> Execute -> Store Orthogonal Primitive Bank + Persistent Register File
  3. LZ77-Compressed Input Understanding (LZPointerEmbedding on <REF(offset, length)>)
  4. Runtime Shared-Basis Weight Deduplication (SharedBasisLinear trained end-to-end!)
  5. Deep zstd Checkpoint Save/Load Round-Trip (BF16 Byte-Shuffle & INT8 + zstd)

Task: Repetitive Sequence Comprehension directly on LZ77-Compressed Inputs!
  A 4-token block [a, b, c, d] is repeated `k` times (k in 2..12), creating raw sequences
  of length 12..52. After LZ77 compression, ALL sequences collapse to ~8 tokens with a
  single <REF(offset, length)> pointer!
  The model must read the compressed stream directly (without decompressing!) and predict:
    ans = (a + b + k) mod 16
  This proves the model genuinely understands BOTH the literal tokens AND the LZ77
  (offset, length) repeat metadata!
"""
import os
import sys
import time
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from model.zstd_compression import LZTokenCompressor
from trainer.foldmind_optim import build_optimizer
from trainer.trainer_utils import get_lr, setup_seed


class LZRepetitiveComprehensionDataset(Dataset):
    """
    Vocab: 0=PAD, 1=BOS, 2=EOS, 3=<REF>, 5=[ANS], 10..25 = integers 0..15.
    Raw sequence: [BOS] + [a, b, c, d] * k + [ANS, ans, EOS]
      where ans = (a + b + k) % 16.
    LZ77 compresses [a, b, c, d] * k into [a, b, c, d, <REF(off=4, len=4*(k-1))>]!
    """

    def __init__(self, num_samples: int, use_lz: bool = True, max_len: int = 64, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        lz = LZTokenCompressor(ref_token_id=3, min_match=4)
        self.use_lz = use_lz
        self.max_len = max_len
        self.items = []
        self.raw_len_sum = 0
        self.comp_len_sum = 0

        for _ in range(num_samples):
            block = torch.randint(0, 16, (4,), generator=g).tolist()
            k = int(torch.randint(2, 13, (1,), generator=g).item())
            ans = (block[0] + block[1] + k) % 16
            raw_seq = [1] + [10 + v for v in block] * k + [5, 10 + ans, 2]
            self.raw_len_sum += len(raw_seq)

            if use_lz:
                c_ids, offs, lens = lz.compress(raw_seq)
                self.comp_len_sum += len(c_ids)
                seq, off, ln = c_ids, offs, lens
            else:
                self.comp_len_sum += len(raw_seq)
                seq = raw_seq
                off = [0] * len(raw_seq)
                ln = [1] * len(raw_seq)

            ans_pos = len(seq) - 2  # position of answer token (before EOS)
            pad_n = max_len - len(seq)
            seq_t = torch.tensor(seq + [0] * pad_n, dtype=torch.long)
            off_t = torch.tensor(off + [0] * pad_n, dtype=torch.long)
            ln_t = torch.tensor(ln + [0] * pad_n, dtype=torch.long)
            labels = torch.full((max_len,), -100, dtype=torch.long)
            labels[ans_pos] = seq_t[ans_pos]
            self.items.append((seq_t, off_t, ln_t, labels, ans_pos - 1))

    @property
    def avg_raw_len(self):
        return self.raw_len_sum / len(self.items)

    @property
    def avg_actual_len(self):
        return self.comp_len_sum / len(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


@torch.no_grad()
def evaluate(model, loader, device, use_lz_args=False):
    model.eval()
    correct = total = 0
    for seq, off, ln, labels, pred_pos in loader:
        seq, off, ln, labels, pred_pos = (
            seq.to(device), off.to(device), ln.to(device), labels.to(device), pred_pos.to(device)
        )
        if use_lz_args:
            out = model(seq, lz_offsets=off, lz_lengths=ln, use_cache=False)
        else:
            out = model(seq, use_cache=False)
        bsz = seq.size(0)
        batch_idx = torch.arange(bsz, device=device)
        preds = out.logits[batch_idx, pred_pos, :].argmax(dim=-1)
        targets = labels[batch_idx, pred_pos + 1]
        correct += (preds == targets).sum().item()
        total += bsz
    return correct / max(1, total)


def train_and_eval(name, cfg, train_ds, val_ds, opt_name, lr, sched, use_lz_args, device, epochs=12):
    setup_seed(42)
    model = FoldMindForCausalLM(cfg).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    optimizer = build_optimizer(model, optimizer_name=opt_name, lr=lr, weight_decay=0.01)
    total_steps = epochs * len(train_loader)

    t0 = time.time()
    step = 0
    for _ in range(epochs):
        model.train()
        for seq, off, ln, labels, _ in train_loader:
            step += 1
            seq, off, ln, labels = seq.to(device), off.to(device), ln.to(device), labels.to(device)
            cur_lr = get_lr(step, total_steps, lr, warmup_ratio=0.08, schedule=sched)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if use_lz_args:
                    out = model(seq, labels=labels, lz_offsets=off, lz_lengths=ln)
                else:
                    out = model(seq, labels=labels)
                loss = out.loss + out.aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    elapsed = time.time() - t0
    acc = evaluate(model, val_loader, device, use_lz_args=use_lz_args)
    print(
        f"  {name:42s} | Params={params_m:.3f}M | AvgSeq={train_ds.avg_actual_len:4.1f} | "
        f"ValAcc={acc*100:5.1f}% | Time={elapsed:4.1f}s"
    )
    return model, acc, val_loader


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("=" * 80)
    print("End-to-End Integrated NanoMind Benchmark (LZ77 + SharedBasis + Looped + Primitives + zstd)")
    print("=" * 80)

    train_raw = LZRepetitiveComprehensionDataset(8000, use_lz=False, max_len=56, seed=42)
    val_raw = LZRepetitiveComprehensionDataset(1500, use_lz=False, max_len=56, seed=999)
    train_lz = LZRepetitiveComprehensionDataset(8000, use_lz=True, max_len=16, seed=42)
    val_lz = LZRepetitiveComprehensionDataset(1500, use_lz=True, max_len=16, seed=999)
    print(f"  LZ77 Sequence Compression: {train_raw.avg_raw_len:.1f} tokens -> {train_lz.avg_actual_len:.1f} tokens "
          f"({train_raw.avg_raw_len / train_lz.avg_actual_len:.2f}x shorter!)\n")

    # 1. Baseline Standard MiniMind on RAW uncompressed sequences
    cfg_std = FoldMindConfig(
        hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        vocab_size=32, max_position_embeddings=64,
    )
    train_and_eval("1. Std-4L on RAW tokens (AdamW)", cfg_std, train_raw, val_raw, "adamw", 1.5e-3, "cosine", False, device)

    # 2. Integrated NanoMind All-in-One on LZ77-COMPRESSED sequences with SharedBasis!
    cfg_nano = FoldMindConfig(
        hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
        vocab_size=32, max_position_embeddings=64,
        use_looped_transformer=True, num_prelude_layers=1, num_loop_layers=2, num_coda_layers=1,
        max_loops=4, loop_prior_prob=0.35, ponder_loss_coef=0.01, halt_entropy_coef=0.005,
        use_gated_attn=True, use_value_residual=True, use_resid_lambdas=True, logit_softcap=30.0,
        use_primitive_bank=True, primitive_dim=32, num_registers=4, primitive_call_cost=1e-3,
        use_lz_input=True,
        use_shared_basis=True, shared_basis_rank=24,
    )
    model_nano, acc_nano, val_lz_loader = train_and_eval(
        "2. NanoMind-AllInOne on LZ77 (SharedBasis)", cfg_nano, train_lz, val_lz, "muon", 1.5e-3, "wsd", True, device
    )

    # 3. Verify save_zstd() -> load_zstd() round-trip accuracy!
    print("\n" + "-" * 80)
    print("Verifying Integrated model.save_zstd() -> MiniMindForCausalLM.load_zstd() Round-Trip:")
    os.makedirs("out/zstd_bench", exist_ok=True)
    fp32_p = "out/zstd_bench/nano_allinone_fp32.pth"
    torch.save({k: v.float().cpu() for k, v in model_nano.state_dict().items()}, fp32_p)
    fp32_kb = os.path.getsize(fp32_p) / 1024.0

    for mode in ("bf16_shuffle", "int8_zstd"):
        zst_p = f"out/zstd_bench/nano_allinone_{mode}.zst"
        nbytes = model_nano.save_zstd(zst_p, mode=mode, zstd_level=9)
        reloaded = FoldMindForCausalLM.load_zstd(cfg_nano, zst_p, device=device)
        acc_reloaded = evaluate(reloaded, val_lz_loader, device, use_lz_args=True)
        print(
            f"  mode={mode:13s} | Size={nbytes/1024.0:6.1f} KB (vs FP32 {fp32_kb:6.1f} KB -> {fp32_kb/(nbytes/1024.0):.2f}x) "
            f"| Reloaded ValAcc={acc_reloaded*100:5.1f}% (orig={acc_nano*100:5.1f}%)"
        )
