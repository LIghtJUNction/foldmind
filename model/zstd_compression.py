"""
NanoMind Compression Suite:
1. Input-Level Semantic-Preserving LZ77 Token Compressor (zstd Stage-1 idea):
   Folds repeated token spans into compact <REF(offset, length)> tokens so inputs with
   heavy repetition shrink dramatically in sequence length & O(S^2) attention compute,
   while remaining 100% semantically intelligible (unlike Stage-2 FSE/Huffman entropy bytes).
2. Runtime Parameter Deduplication (SharedBasisLinear):
   Shares a common weight matrix W_shared across layers/projections + tiny low-rank
   residual (B_l @ A_l), eliminating redundant matrices at runtime.
3. Storage/Loading Deep zstd Integration (ZipNN-style Byte-Shuffle + Quantization + zstd):
   Separates high-redundancy exponent/scale bytes from mantissa/quantized bytes before
   zstd compression, achieving high compression ratios with GB/s decompression speed.
"""
import io
import os
import struct
import subprocess
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Input-Level Semantic-Preserving LZ77 Token Compressor (zstd Stage-1)
# ============================================================================
class LZTokenCompressor:
    """
    Token-level LZ77 compressor (zstd's matching stage without FSE entropy scrambling).
    Replaces repeated spans of length >= min_match with a single (REF_TOKEN, offset, length)
    descriptor, enabling models to process highly repetitive inputs with much shorter S.
    """

    def __init__(self, ref_token_id: int = 3, min_match: int = 4, max_window: int = 2048):
        self.ref_token_id = ref_token_id
        self.min_match = min_match
        self.max_window = max_window

    def compress(self, token_ids):
        """
        Returns:
          comp_ids: list[int]  (compressed token sequence; REF_TOKEN marks folded repeats)
          offsets:  list[int]  (0 for literal token, relative offset > 0 for REF_TOKEN)
          lengths:  list[int]  (1 for literal token, match length >= min_match for REF_TOKEN)
        """
        n = len(token_ids)
        comp_ids, offsets, lengths = [], [], []
        # Hash index mapping min_match-gram -> list of start positions
        index = {}
        i = 0
        m = self.min_match

        while i < n:
            best_len = 0
            best_off = 0
            if i + m <= n:
                key = tuple(token_ids[i : i + m])
                candidates = index.get(key)
                if candidates:
                    for pos in reversed(candidates[-16:]):
                        off = i - pos
                        if off > self.max_window:
                            break
                        # Extend match
                        ml = m
                        while i + ml < n and token_ids[pos + ml] == token_ids[i + ml]:
                            ml += 1
                        if ml > best_len:
                            best_len = ml
                            best_off = off
                index.setdefault(key, []).append(i)

            if best_len >= m:
                comp_ids.append(self.ref_token_id)
                offsets.append(best_off)
                lengths.append(best_len)
                # Index intermediate positions for future matches
                for k in range(1, min(best_len, 8)):
                    if i + k + m <= n:
                        k2 = tuple(token_ids[i + k : i + k + m])
                        index.setdefault(k2, []).append(i + k)
                i += best_len
            else:
                comp_ids.append(int(token_ids[i]))
                offsets.append(0)
                lengths.append(1)
                i += 1

        return comp_ids, offsets, lengths

    def decompress(self, comp_ids, offsets, lengths):
        """Exact lossless reconstruction of original token_ids."""
        out = []
        for tok, off, ln in zip(comp_ids, offsets, lengths):
            if tok == self.ref_token_id and off > 0:
                start = len(out) - off
                for k in range(ln):
                    out.append(out[start + k])
            else:
                out.append(tok)
        return out


class LZPointerEmbedding(nn.Module):
    """
    Drop-in embedding wrapper that lets a Transformer natively understand LZ77-compressed
    token streams by injecting (log_offset, log_length) embeddings on <REF> tokens.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.ptr_proj = nn.Linear(2, hidden_size, bias=False)
        nn.init.normal_(self.ptr_proj.weight, mean=0.0, std=0.02)

    def forward(self, emb: torch.Tensor, offsets: torch.Tensor, lengths: torch.Tensor):
        # offsets, lengths: [B, S]
        is_ref = (offsets > 0).to(emb.dtype).unsqueeze(-1)
        feats = torch.stack(
            [torch.log1p(offsets.float()), torch.log1p(lengths.float())], dim=-1
        ).to(emb.dtype)
        return emb + is_ref * self.ptr_proj(feats)


# ============================================================================
# 2. Runtime Weight Matrix Deduplication (Shared Basis + Low-Rank Residual)
# ============================================================================
class SharedBasisLinear(nn.Module):
    """
    Eliminates redundant weight matrices across layers at runtime:
      W_l = scale * W_shared + (B_l @ A_l)
    Multiple layers point to the SAME `shared_weight` parameter, storing only a tiny
    rank-r adapter (r << min(in_f, out_f)).
    """

    def __init__(self, shared_weight: nn.Parameter, rank: int = 16):
        super().__init__()
        out_f, in_f = shared_weight.shape
        self.shared_weight = shared_weight
        self.scale = nn.Parameter(torch.ones(1))
        self.lora_A = nn.Parameter(torch.randn(rank, in_f) * (1.0 / (in_f ** 0.5)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.shared_weight) * self.scale.to(x.dtype)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return base + delta


def deduplicate_model_weights(model: nn.Module, rank: int = 16):
    """
    Replaces duplicate projection matrices across Transformer layers with SharedBasisLinear
    initialized via SVD of (W_l - W_mean), preserving accuracy while slashing unique params!
    Applies to: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj across layers.
    Accepts either MiniMindForCausalLM or MiniMindModel.
    """
    target_model = getattr(model, "model", model)
    layers = getattr(target_model, "layers", None)
    if layers is None or len(layers) <= 1:
        return 0

    # Deduplicate module references in case layers contains aliases
    unique_layers = []
    seen_ids = set()
    for layer in layers:
        if id(layer) not in seen_ids:
            seen_ids.add(id(layer))
            unique_layers.append(layer)
    if len(unique_layers) <= 1:
        return 0

    # Group linear modules by (subpath, shape)
    groups = {}
    for layer_idx, layer in enumerate(unique_layers):
        for sub_name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear) and any(
                sub_name.endswith(k) for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
            ):
                key = (sub_name, tuple(mod.weight.shape))
                groups.setdefault(key, []).append((layer, sub_name, mod))

    replaced = 0
    for (sub_name, shape), items in groups.items():
        if len(items) <= 1:
            continue
        # Compute shared basis as mean weight across layers
        with torch.no_grad():
            mean_w = torch.stack([m.weight.data.float() for _, _, m in items], dim=0).mean(dim=0)
            shared_param = nn.Parameter(mean_w.to(items[0][2].weight.dtype))
            # Register shared_param once on target_model
            safe_key = f"shared_{sub_name.replace('.', '_')}_{shape[0]}x{shape[1]}"
            setattr(target_model, safe_key, shared_param)

            for layer, sname, mod in items:
                diff = (mod.weight.data.float() - mean_w)
                eff_rank = min(rank, min(shape[0], shape[1]))
                U, S, Vh = torch.linalg.svd(diff, full_matrices=False)
                sb = SharedBasisLinear(shared_param, rank=eff_rank).to(mod.weight.device, dtype=mod.weight.dtype)
                sb.lora_B.data.copy_((U[:, :eff_rank] * S[:eff_rank].unsqueeze(0)).to(mod.weight.dtype))
                sb.lora_A.data.copy_(Vh[:eff_rank, :].to(mod.weight.dtype))

                # Replace submodule on parent
                parts = sname.split(".")
                parent = layer
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], sb)
                replaced += 1

    return replaced


# ============================================================================
# 3. Deep zstd Weight Codec (ZipNN-style Byte-Shuffle + Quantization + zstd)
# ============================================================================
def _zstd_compress(data: bytes, level: int = 9) -> bytes:
    proc = subprocess.run(
        ["zstd", f"-{level}", "-c", "-q"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def _zstd_decompress(data: bytes) -> bytes:
    proc = subprocess.run(
        ["zstd", "-d", "-c", "-q"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def _bf16_byte_shuffle(t_bf16: torch.Tensor) -> bytes:
    """
    ZipNN-style Exponent-Mantissa byte shuffle for bfloat16 tensors:
    BF16 has 2 bytes: high byte = [1-bit sign | 7-bit exponent] (HIGHLY repetitive!),
    low byte = [1-bit exp | 7-bit mantissa].
    Separating high bytes and low bytes lets zstd compress exponent stream massively!
    """
    raw = t_bf16.reshape(-1).contiguous().view(torch.uint8).view(-1, 2).cpu()
    # Little-endian: raw[:, 1] is high byte (sign+exp), raw[:, 0] is low byte (mantissa)
    high_bytes = raw[:, 1].contiguous().numpy().tobytes()
    low_bytes = raw[:, 0].contiguous().numpy().tobytes()
    return high_bytes + low_bytes


def _bf16_byte_unshuffle(buf: bytes, shape) -> torch.Tensor:
    half = len(buf) // 2
    high = torch.frombuffer(bytearray(buf[:half]), dtype=torch.uint8)
    low = torch.frombuffer(bytearray(buf[half:]), dtype=torch.uint8)
    interleaved = torch.stack([low, high], dim=-1).reshape(-1)
    return interleaved.view(torch.bfloat16).reshape(shape)


def save_zstd_checkpoint(
    state_dict: dict,
    path: str,
    mode: str = "bf16_shuffle",
    zstd_level: int = 9,
):
    """
    Modes:
      - 'bf16_naive':   raw bfloat16 bytes + zstd (baseline)
      - 'bf16_shuffle': ZipNN-style BF16 exponent/mantissa byte-shuffle + zstd (LOSSLESS)
      - 'int8_zstd':    per-channel symmetric INT8 quantization + zstd (near-lossless)
    """
    meta = {"mode": mode, "tensors": []}
    payload_chunks = []
    seen_ptrs = {}

    for name, tensor in state_dict.items():
        # Deduplicate shared/tied weights (e.g. tied embeddings, SharedBasisLinear, Looped aliases)
        ptr_key = (tensor.data_ptr(), tuple(tensor.shape), str(tensor.dtype))
        if ptr_key in seen_ptrs:
            meta["tensors"].append({"name": name, "alias_of": seen_ptrs[ptr_key]})
            continue
        seen_ptrs[ptr_key] = name

        t = tensor.detach().cpu()
        shape = list(t.shape)
        if mode == "bf16_naive":
            tb = t.to(torch.bfloat16).reshape(-1).contiguous()
            raw = tb.view(torch.uint8).numpy().tobytes()
            meta["tensors"].append({"name": name, "shape": shape, "kind": "bf16_raw", "nbytes": len(raw)})
            payload_chunks.append(raw)
        elif mode == "bf16_shuffle":
            tb = t.to(torch.bfloat16).contiguous()
            raw = _bf16_byte_shuffle(tb)
            meta["tensors"].append({"name": name, "shape": shape, "kind": "bf16_shuf", "nbytes": len(raw)})
            payload_chunks.append(raw)
        elif mode == "int8_zstd":
            if t.ndim >= 2 and t.numel() >= 1024:
                tf = t.float()
                max_val = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                scale = (max_val / 127.0).squeeze(-1).to(torch.float16).contiguous()
                q = torch.round(tf / (scale.float().unsqueeze(-1))).clamp(-127, 127).to(torch.int8).contiguous()
                q_bytes = q.view(torch.uint8).numpy().tobytes()
                s_bytes = scale.view(torch.uint8).numpy().tobytes()
                meta["tensors"].append({
                    "name": name, "shape": shape, "kind": "int8",
                    "q_nbytes": len(q_bytes), "s_nbytes": len(s_bytes),
                })
                payload_chunks.append(q_bytes)
                payload_chunks.append(s_bytes)
            else:
                tb = t.to(torch.bfloat16).contiguous()
                raw = _bf16_byte_shuffle(tb)
                meta["tensors"].append({"name": name, "shape": shape, "kind": "bf16_shuf", "nbytes": len(raw)})
                payload_chunks.append(raw)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    import json
    header = json.dumps(meta).encode("utf-8")
    raw_stream = struct.pack("<I", len(header)) + header + b"".join(payload_chunks)
    compressed = _zstd_compress(raw_stream, level=zstd_level)
    with open(path, "wb") as f:
        f.write(compressed)
    return len(compressed)


def load_zstd_checkpoint(path: str) -> dict:
    import json
    with open(path, "rb") as f:
        compressed = f.read()
    raw_stream = _zstd_decompress(compressed)
    header_len = struct.unpack("<I", raw_stream[:4])[0]
    meta = json.loads(raw_stream[4 : 4 + header_len].decode("utf-8"))
    offset = 4 + header_len

    state_dict = {}
    for item in meta["tensors"]:
        name = item["name"]
        if "alias_of" in item:
            state_dict[name] = state_dict[item["alias_of"]]
            continue
        shape = tuple(item["shape"])
        kind = item["kind"]
        if kind == "bf16_raw":
            nb = item["nbytes"]
            buf = raw_stream[offset : offset + nb]
            offset += nb
            state_dict[name] = torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(torch.bfloat16).reshape(shape).clone()
        elif kind == "bf16_shuf":
            nb = item["nbytes"]
            buf = raw_stream[offset : offset + nb]
            offset += nb
            state_dict[name] = _bf16_byte_unshuffle(buf, shape).clone()
        elif kind == "int8":
            qb = item["q_nbytes"]
            sb = item["s_nbytes"]
            q_buf = raw_stream[offset : offset + qb]
            offset += qb
            s_buf = raw_stream[offset : offset + sb]
            offset += sb
            q = torch.frombuffer(bytearray(q_buf), dtype=torch.int8).reshape(shape)
            scale = torch.frombuffer(bytearray(s_buf), dtype=torch.float16).reshape(shape[:-1] + (1,))
            state_dict[name] = (q.float() * scale.float()).to(torch.bfloat16)
    return state_dict
