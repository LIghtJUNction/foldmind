"""
FoldMind 3-Tier Vocabulary Architecture:
  Tier 0 — Base Byte Vocab (260 tokens: raw bytes 0..255 + PAD/BOS/EOS/SEP; zero BPE!)
  Tier 1 — Learned Internal Vocab (end-to-end byte-chunk encoder + VQ concept codebook
           with anti-collapse utilization loss)
  Tier 2 — Runtime Dynamic Vocab (online per-session byte-span dictionary + pooled neural
           embeddings + Pointer-Generator Dynamic Logits Head so the model can both READ
           and GENERATE brand-new session-specific tokens losslessly!)
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
SEP_ID = 259
BASE_VOCAB_SIZE = 260


# ============================================================================
# Tier 2: Online Per-Session Dynamic Vocab (Lossless Byte-Span Dictionary)
# ============================================================================
class RuntimeDynamicVocab:
    """
    Maintains a live, per-session dynamic vocabulary of recurring byte spans
    (e.g., rare identifiers, user names, domain terms, repeated paths).
    - Token IDs 0..259: base bytes + control tokens
    - Token IDs 260..(260 + K_dyn - 1): live session dynamic tokens
    """

    def __init__(self, max_dyn_tokens: int = 128, min_span_bytes: int = 4, max_span_bytes: int = 32):
        self.max_dyn_tokens = max_dyn_tokens
        self.min_span_bytes = min_span_bytes
        self.max_span_bytes = max_span_bytes
        self.span_to_id: Dict[bytes, int] = {}
        self.id_to_span: List[bytes] = []
        self._seen_counts: Dict[bytes, int] = {}
        self.dyn_embeddings: Optional[torch.Tensor] = None  # [K_dyn, D]

    @property
    def num_dynamic(self) -> int:
        return len(self.id_to_span)

    def register_span(self, span: bytes) -> int:
        if span in self.span_to_id:
            return self.span_to_id[span]
        if len(self.id_to_span) >= self.max_dyn_tokens:
            return -1
        dyn_idx = len(self.id_to_span)
        tok_id = BASE_VOCAB_SIZE + dyn_idx
        self.span_to_id[span] = tok_id
        self.id_to_span.append(span)
        return tok_id

    def observe_and_mint(self, raw_bytes: bytes, min_freq: int = 2) -> List[bytes]:
        """
        Online discovery: scans incoming bytes for recurring ASCII/UTF-8 spans
        (length >= min_span_bytes) and mints new dynamic tokens once seen >= min_freq times.
        """
        import re
        minted = []
        try:
            text = raw_bytes.decode("utf-8")
            candidates = [s.encode("utf-8") for s in re.split(r"[\s,.;:()\[\]{}<>\"'=/\\|，。！？；：、]+", text) if s]
        except UnicodeDecodeError:
            # Pure binary fallback
            candidates = [raw_bytes[i : i + 8] for i in range(0, len(raw_bytes) - 7, 4)]

        for span in candidates:
            if self.min_span_bytes <= len(span) <= self.max_span_bytes:
                self._seen_counts[span] = self._seen_counts.get(span, 0) + 1
                if self._seen_counts[span] >= min_freq and span not in self.span_to_id:
                    if self.register_span(span) != -1:
                        minted.append(span)
        return minted

    def encode(self, raw_bytes: bytes) -> List[int]:
        """Greedy longest-match encoding using current dynamic vocab + raw bytes fallback."""
        if not self.span_to_id:
            return list(raw_bytes)
        out: List[int] = []
        i = 0
        n = len(raw_bytes)
        max_l = min(self.max_span_bytes, max((len(s) for s in self.id_to_span), default=0))
        while i < n:
            matched_id = None
            matched_len = 0
            for l in range(min(max_l, n - i), self.min_span_bytes - 1, -1):
                sub = raw_bytes[i : i + l]
                tid = self.span_to_id.get(sub)
                if tid is not None:
                    matched_id = tid
                    matched_len = l
                    break
            if matched_id is not None:
                out.append(matched_id)
                i += matched_len
            else:
                out.append(raw_bytes[i])
                i += 1
        return out

    def decode(self, token_ids: List[int]) -> bytes:
        """100% lossless byte-exact decoding of base bytes + dynamic tokens."""
        buf = bytearray()
        for tid in token_ids:
            if 0 <= tid <= 255:
                buf.append(tid)
            elif tid >= BASE_VOCAB_SIZE:
                dyn_idx = tid - BASE_VOCAB_SIZE
                if dyn_idx < len(self.id_to_span):
                    buf.extend(self.id_to_span[dyn_idx])
        return bytes(buf)


# ============================================================================
# Tier 0 + Tier 1: Byte Embedding + Learned Internal Concept Codebook
# ============================================================================
class LearnedInternalVocabEncoder(nn.Module):
    """
    Maps raw base-byte sequences (and live dynamic tokens) through:
      1. Base byte embedding (260 x D)
      2. Local causal Conv1d encoder (builds n-gram byte features)
      3. Learned Internal Concept Codebook (K_internal prototypes, Straight-Through VQ
         with commitment + anti-collapse entropy diversity loss)
    Also dynamically computes neural embeddings for any newly minted RuntimeDynamicVocab spans!
    """

    def __init__(self, hidden_size: int, num_internal_codes: int = 512, commit_coef: float = 0.25, div_coef: float = 0.05):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_internal_codes = num_internal_codes
        self.commit_coef = commit_coef
        self.div_coef = div_coef

        self.byte_embed = nn.Embedding(BASE_VOCAB_SIZE, hidden_size)
        # Causal 1D conv over bytes (padding=3 on left -> strictly causal!)
        self.local_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=4, padding=0)
        self.local_norm = nn.RMSNorm(hidden_size)
        # Learned internal concept vocabulary codebook
        self.codebook = nn.Parameter(torch.randn(num_internal_codes, hidden_size) * (1.0 / math.sqrt(hidden_size)))
        self.mix_gate = nn.Parameter(torch.tensor(0.0))  # blends continuous byte features + discrete internal code

        self.last_aux_loss = None
        self.last_utilization = 0.0

    def compute_dynamic_span_embeddings(self, dyn_vocab: RuntimeDynamicVocab, device) -> Optional[torch.Tensor]:
        """Build neural embeddings [K_dyn, D] for all minted dynamic spans by encoding their raw bytes."""
        if dyn_vocab.num_dynamic == 0:
            return None
        embs = []
        for span in dyn_vocab.id_to_span:
            b_ids = torch.tensor([list(span)], dtype=torch.long, device=device)  # [1, L]
            e = self.byte_embed(b_ids)                                           # [1, L, D]
            e_pad = F.pad(e.transpose(1, 2), (3, 0))
            c = self.local_norm(self.local_conv(e_pad).transpose(1, 2))          # [1, L, D]
            embs.append(c.mean(dim=1).squeeze(0))                                # [D]
        return torch.stack(embs, dim=0)  # [K_dyn, D]

    def forward(self, token_ids: torch.Tensor, dyn_embeddings: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        token_ids: [B, S] containing base IDs (0..259) and optional dynamic IDs (>= 260).
        dyn_embeddings: [K_dyn, D] computed from RuntimeDynamicVocab.
        """
        bsz, seq_len = token_ids.shape
        if dyn_embeddings is not None and (token_ids >= BASE_VOCAB_SIZE).any():
            full_table = torch.cat([self.byte_embed.weight, dyn_embeddings.to(self.byte_embed.weight.dtype)], dim=0)
            x = F.embedding(token_ids, full_table)
        else:
            x = self.byte_embed(token_ids.clamp(max=BASE_VOCAB_SIZE - 1))

        # Causal local byte context
        x_pad = F.pad(x.transpose(1, 2), (3, 0))
        h = self.local_norm(x + self.local_conv(x_pad).transpose(1, 2))

        # Lookup learned internal concept vocabulary (cosine similarity VQ + Straight-Through)
        h_n = F.normalize(h.float(), dim=-1)
        cb_n = F.normalize(self.codebook.float(), dim=-1)
        sim = torch.matmul(h_n, cb_n.T)  # [B, S, K_internal]
        code_idx = sim.argmax(dim=-1)    # [B, S]
        z_q = F.embedding(code_idx, self.codebook).to(h.dtype)

        # Straight-through quantization + learnable residual blend
        z_st = h + (z_q - h).detach()
        g = torch.sigmoid(self.mix_gate).to(h.dtype)
        out = (1.0 - g) * h + g * z_st

        # Anti-collapse auxiliary loss (commitment + codebook entropy/diversity)
        if self.training:
            commit_loss = F.mse_loss(h.float(), z_q.detach().float()) + F.mse_loss(z_q.float(), h.detach().float())
            soft_p = F.softmax(sim * 5.0, dim=-1).mean(dim=(0, 1))  # [K_internal]
            div_loss = (soft_p.pow(2).sum() * self.num_internal_codes) - 1.0
            self.last_aux_loss = (self.commit_coef * commit_loss + self.div_coef * div_loss).to(h.dtype)
        else:
            self.last_aux_loss = h.new_zeros(())

        with torch.no_grad():
            self.last_utilization = code_idx.unique().numel() / float(self.num_internal_codes)

        return out


class DynamicVocabLMHead(nn.Module):
    """
    Unified output head producing logits over BOTH Base Byte Vocab (260) AND
    live Runtime Dynamic Vocab (K_dyn) via a Pointer-Generator dot product!
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.base_head = nn.Linear(hidden_size, BASE_VOCAB_SIZE, bias=False)
        self.dyn_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scale = 1.0 / math.sqrt(hidden_size)

    def forward(self, hidden: torch.Tensor, dyn_embeddings: Optional[torch.Tensor] = None) -> torch.Tensor:
        base_logits = self.base_head(hidden)  # [B, S, 260]
        if dyn_embeddings is None or dyn_embeddings.size(0) == 0:
            return base_logits
        q_dyn = self.dyn_proj(hidden)
        dyn_logits = torch.matmul(q_dyn, dyn_embeddings.to(hidden.dtype).T) * self.scale  # [B, S, K_dyn]
        return torch.cat([base_logits, dyn_logits], dim=-1)
