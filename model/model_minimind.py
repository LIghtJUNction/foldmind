"""
Backward-compatible shim re-exporting FoldMind classes under MiniMind names.
Core implementation now lives in `model/model_foldmind.py`.
"""
from model.model_foldmind import (  # noqa: F401
    FoldMindConfig,
    FoldMindBlock,
    FoldMindModel,
    FoldMindForCausalLM,
    MiniMindConfig,
    MiniMindBlock,
    MiniMindModel,
    MiniMindForCausalLM,
    RMSNorm,
    Attention,
    FeedForward,
    MOEFeedForward,
    precompute_freqs_cis,
    apply_rotary_pos_emb,
    repeat_kv,
)
