"""
Compatibility re-export shim pointing exclusively to the 2-Simplicial FoldMind architecture.
Standard self-attention is removed from the production model path.
"""
from model.model_foldmind import (  # noqa: F401
    SIMPLICIAL_ARCH_VERSION,
    FoldMindConfig,
    FoldMindBlock,
    FoldMindModel,
    FoldMindForCausalLM,
    MiniMindConfig,
    MiniMindBlock,
    MiniMindModel,
    MiniMindForCausalLM,
    RMSNorm,
    SimplicialAttention2D,
    FeedForward,
    MOEFeedForward,
    validate_simplicial_state_dict,
)
