"""
FoldMind Infinite-Context Streaming Engine with Input/Output Stream Decoupling.

Eliminates the hard `max_position_embeddings` wall while keeping 2-Simplicial Attention
strictly O(1) in GPU VRAM and O(W^2) per decode step regardless of total stream length:

  [Unbounded Input Stream (10k / 100k / 1M+ tokens)]
         │
         ▼
  Evicted chunks -> InfiniteEpisodicMemory (CPU/Disk: pooled vectors + exact byte handles + bridge keys)
         │  (Top-K hybrid semantic + lexical/bridge retrieval on demand)
         ▼
  Bounded GPU Working Window (len <= W): [Sink Slots | Retrieved Memory Slots | Recent Local Window]
         │
         ▼
  FoldMind 2-Simplicial Core (local window positions 0..W-1 -> NEVER overflows pos_embed!)
         │
         ▼
  [Decoupled Output Stream (User Stream + Instructional Decoding)]
    - Expanded outputs & generated prose NEVER auto-refeed into GPU working window!
    - Stored only as compact handles in Episodic Memory if later bounded inspection is needed.

Honest limitation:
  This is bounded-window + episodic-retrieval infinite context, NOT exact global O(n^3)
  attention over all past tokens. Long-range recall quality is bounded by retrieval accuracy.
"""
import asyncio
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F


@dataclass
class MemoryChunk:
    chunk_id: int
    start_token_pos: int
    end_token_pos: int
    token_ids: List[int]
    text: str
    keywords: Set[str]
    vec_cpu: torch.Tensor       # normalized [hidden_size] fp32 on CPU (zero GPU VRAM!)
    source: str = "input"       # "input" | "output_handle"


class InfiniteEpisodicMemory:
    """
    Unbounded CPU-resident episodic memory store with hybrid retrieval
    (inverted keyword/bridge-key index + cosine vector similarity).
    Zero GPU VRAM growth as context scales to 100,000+ tokens.
    """

    def __init__(self):
        self.chunks: List[MemoryChunk] = []
        self._kw_index: Dict[str, List[int]] = {}
        self.total_tokens_archived: int = 0

    @staticmethod
    def _extract_keywords(text: str) -> Set[str]:
        return {t.lower() for t in re.findall(r"[\u4e00-\u9fff]{2,4}|[a-zA-Z0-9_]{3,}", text)}

    def add_chunk(
        self,
        start_pos: int,
        token_ids: List[int],
        text: str,
        vec: torch.Tensor,
        source: str = "input",
    ) -> MemoryChunk:
        cid = len(self.chunks)
        kws = self._extract_keywords(text)
        vec_cpu = F.normalize(vec.detach().float().cpu().reshape(-1), dim=0)
        ch = MemoryChunk(
            chunk_id=cid,
            start_token_pos=start_pos,
            end_token_pos=start_pos + len(token_ids),
            token_ids=list(token_ids),
            text=text,
            keywords=kws,
            vec_cpu=vec_cpu,
            source=source,
        )
        self.chunks.append(ch)
        for k in kws:
            self._kw_index.setdefault(k, []).append(cid)
        self.total_tokens_archived += len(token_ids)
        return ch

    def retrieve(self, query_text: str, query_vec: Optional[torch.Tensor] = None, top_k: int = 2) -> List[MemoryChunk]:
        if not self.chunks or top_k <= 0:
            return []
        q_kws = self._extract_keywords(query_text)

        # 1. Fast candidate pre-selection via inverted keyword index (O(1) w.r.t. total length!)
        cand_scores: Dict[int, float] = {}
        for k in q_kws:
            for cid in self._kw_index.get(k, [])[-32:]:
                cand_scores[cid] = cand_scores.get(cid, 0.0) + 2.0

        # Always include a few most recent chunks as recency candidates
        for cid in range(max(0, len(self.chunks) - 4), len(self.chunks)):
            cand_scores.setdefault(cid, 0.1)

        if query_vec is not None and cand_scores:
            qv = F.normalize(query_vec.detach().float().cpu().reshape(-1), dim=0)
            for cid in list(cand_scores.keys()):
                cos = float(torch.dot(qv, self.chunks[cid].vec_cpu).item())
                cand_scores[cid] += max(0.0, cos)

        ranked = sorted(cand_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [self.chunks[cid] for cid, _ in ranked]


class InfiniteContextSession:
    """
    Decoupled Infinite-Context Session for FoldMindForCausalLM (2-Simplicial Attention):
      - Input stream (`ingest_text`): accepts unlimited tokens without ever exceeding GPU window W.
        Older chunks are evicted to InfiniteEpisodicMemory on CPU (O(1) GPU VRAM!).
      - Output stream (`generate_response_stream`): builds a bounded working window
        [Retrieved Memory | Recent Local Window] <= W tokens, runs 2-Simplicial decoding,
        and NEVER floods the input working window with raw/expanded output tokens!
    """

    def __init__(
        self,
        model,
        tokenizer,
        device,
        working_window: int = 128,
        chunk_tokens: int = 32,
        retrieve_top_k: int = 2,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.working_window = min(working_window, model.config.max_position_embeddings - 32)
        self.chunk_tokens = chunk_tokens
        self.retrieve_top_k = retrieve_top_k

        self.memory = InfiniteEpisodicMemory()
        self.recent_ids: List[int] = []
        self.recent_start_pos: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.output_handles: List[str] = []

    @torch.no_grad()
    def _embed_chunk_vec(self, token_ids: List[int]) -> torch.Tensor:
        """Fast O(L) mean-pooled embedding vector for episodic memory indexing (no O(n^3) cost!)."""
        t = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        emb = self.model.model.embed_tokens(t).float().mean(dim=1).squeeze(0)
        return emb

    def ingest_text(self, text: str) -> int:
        """
        Ingest arbitrarily long text into the decoupled Input Stream.
        Automatically evicts overflow chunks to InfiniteEpisodicMemory so `len(recent_ids)`
        NEVER exceeds `working_window` (strictly O(1) GPU memory at any stream length!).
        """
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            return 0
        self.recent_ids.extend(ids)
        self.total_input_tokens += len(ids)

        # Evict oldest chunks whenever recent_ids exceeds working_window
        keep_limit = max(self.chunk_tokens, self.working_window // 2)
        while len(self.recent_ids) > keep_limit + self.chunk_tokens:
            evict_ids = self.recent_ids[: self.chunk_tokens]
            self.recent_ids = self.recent_ids[self.chunk_tokens :]
            evict_txt = self.tokenizer.decode(evict_ids, skip_special_tokens=True)
            vec = self._embed_chunk_vec(evict_ids)
            self.memory.add_chunk(self.recent_start_pos, evict_ids, evict_txt, vec, source="input")
            self.recent_start_pos += len(evict_ids)

        return len(ids)

    def build_bounded_working_prompt(self, query_text: str) -> Tuple[List[int], List[MemoryChunk]]:
        """
        Assemble a strictly bounded GPU working window (<= working_window tokens):
          [Retrieved Episodic Memory Chunks] + [Recent Working Window] + [Current Query]
        """
        q_ids = self.tokenizer.encode(query_text, add_special_tokens=False)
        q_vec = self._embed_chunk_vec(q_ids) if q_ids else None
        retrieved = self.memory.retrieve(query_text, query_vec=q_vec, top_k=self.retrieve_top_k)

        mem_ids: List[int] = []
        mem_budget = self.working_window // 2
        for ch in retrieved:
            if len(mem_ids) + len(ch.token_ids) <= mem_budget:
                mem_ids.extend(ch.token_ids)

        # Fill remaining budget with query + most recent local tokens
        rem = max(8, self.working_window - len(mem_ids) - len(q_ids))
        tail_recent = self.recent_ids[-rem:] if rem > 0 else []
        combined = (mem_ids + tail_recent + q_ids)[-self.working_window :]
        return combined, retrieved

    @torch.inference_mode()
    def generate_decoupled(self, query_text: str, max_new_tokens: int = 32):
        """
        Run real 2-Simplicial generation strictly on the bounded working window.
        Output tokens are yielded to the Output Stream and NEVER injected into `self.recent_ids`!
        """
        prompt_ids, retrieved = self.build_bounded_working_prompt(query_text)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attn_mask = torch.ones_like(inp)
        stats: Dict[str, Any] = {}

        chunks = list(
            self.model.generate_stream(
                inputs=inp,
                tokenizer=self.tokenizer,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
                stats=stats,
            )
        )
        out_text = "".join(chunks)
        self.total_output_tokens += stats.get("model_generated_tokens", 0)
        # Register ONLY a tiny handle string; do NOT append output tokens into recent_ids!
        self.output_handles.append(f"out_{len(self.output_handles)}:{len(out_text)}c")
        return out_text, retrieved, stats
