"""
FoldMind Core Architecture: Global Causal 2-Simplicial (Ternary) Attention Transformer.

Every attention layer uses exact tiled Global Causal 2-Simplicial Attention exclusively:
  - Per-head independent projections: q, a, b, u, v (plus o_proj)
  - Joint softmax over all valid ordered pairs (j, k) with j <= i, k <= i, excluding padding:
      s[i, j, k] = sum_d (q[i, d] * a[j, d] * b[k, d]) / sqrt(head_dim)
      o[i, d]    = sum_{j, k} P[i, j, k] * (u[j, d] * v[k, d])
  - Exact online softmax tiling in forward + O(n)-memory block recomputation in backward
  - Autoregressive AB-UV cache (a, b, u, v) for O(n^2) single-token decoding
  - Strict rejection of legacy standard-attention checkpoints
"""
import math
import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

from model.simplicial_attention import tiled_simplicial_attention
from model.zstd_compression import save_zstd_checkpoint, load_zstd_checkpoint
from model.omni_modal import OmniModalEncoder, MOD_TEXT
from model.instruction_decoding import (
    BufferRegistry,
    DualStreamExecutor,
    ExecutionBudget,
    ProgramCancelledError,
)

SIMPLICIAL_ARCH_VERSION = "foldmind-2simplicial-v1"


class FoldMindConfig(PretrainedConfig):
    model_type = "foldmind_2simplicial"

    def __init__(self, hidden_size=512, num_hidden_layers=6, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        self.arch_version = kwargs.get("arch_version", SIMPLICIAL_ARCH_VERSION)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", "silu")
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 512)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        # 2-Simplicial tiling parameters (exact online softmax, never changes math)
        self.simplicial_block_q = kwargs.get("simplicial_block_q", 32)
        self.simplicial_block_k = kwargs.get("simplicial_block_k", 32)
        # Native Omni-Modal Frontend (Image, Audio, Video -> unified 2-Simplicial token space)
        self.use_omni_modal = kwargs.get("use_omni_modal", False)
        self.image_patch_size = kwargs.get("image_patch_size", 16)
        self.video_tube_t = kwargs.get("video_tube_t", 2)
        # MoE specific configs (reused FFN infrastructure)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)
        self.n_shared_experts = kwargs.get("n_shared_experts", 0)
        self.use_aux_free_moe = kwargs.get("use_aux_free_moe", False)
        self.moe_bias_update_speed = kwargs.get("moe_bias_update_speed", 1e-3)


def validate_simplicial_state_dict(state_dict: dict, source: str = "checkpoint") -> None:
    """
    Explicitly reject legacy standard-attention (Q/K/V) MiniMind/Transformer checkpoints.
    Raises ValueError with clear migration guidance.
    """
    keys = set(state_dict.keys())
    has_legacy_k = any("self_attn.k_proj" in k for k in keys)
    has_a = any("self_attn.a_proj" in k for k in keys)
    has_b = any("self_attn.b_proj" in k for k in keys)
    has_u = any("self_attn.u_proj" in k for k in keys)
    has_v = any("self_attn.v_proj" in k for k in keys)

    if has_legacy_k or not (has_a and has_b and has_u and has_v):
        raise ValueError(
            f"[Incompatible Checkpoint] Refusing to load {source}: "
            f"this repository uses Global Causal 2-Simplicial Attention ({SIMPLICIAL_ARCH_VERSION}) "
            f"requiring per-head (q_proj, a_proj, b_proj, u_proj, v_proj) weights. "
            f"Detected legacy standard-attention checkpoint (has_k_proj={has_legacy_k}, "
            f"has_abuv=({has_a},{has_b},{has_u},{has_v})). "
            f"Please train from scratch with --from_weight none."
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)


class SimplicialAttention2D(nn.Module):
    """
    Global Causal 2-Simplicial Attention (the sole attention mechanism in FoldMind).
    Each head has independent q, a, b, u, v projections of dimension head_dim.
    Autoregressive cache stores (a, b, u, v) with shape [B, H, past_len, D].
    """

    def __init__(self, config: FoldMindConfig):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.block_q = config.simplicial_block_q
        self.block_k = config.simplicial_block_k
        proj_dim = self.n_heads * self.head_dim

        # Independent projections per head for query (q), two evidence keys (a, b), two values (u, v)
        self.q_proj = nn.Linear(config.hidden_size, proj_dim, bias=False)
        self.a_proj = nn.Linear(config.hidden_size, proj_dim, bias=False)
        self.b_proj = nn.Linear(config.hidden_size, proj_dim, bias=False)
        self.u_proj = nn.Linear(config.hidden_size, proj_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, proj_dim, bias=False)
        self.o_proj = nn.Linear(proj_dim, config.hidden_size, bias=False)

        # Per-head RMSNorm on q, a, b prevents cubic score blowup in trilinear products
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.a_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.b_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, past_abuv=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape

        q = self.q_norm(self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        a = self.a_norm(self.a_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        b = self.b_norm(self.b_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        u = self.u_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q_start = 0
        if past_abuv is not None:
            past_a, past_b, past_u, past_v = past_abuv
            q_start = past_a.shape[2]
            a = torch.cat([past_a, a], dim=2)
            b = torch.cat([past_b, b], dim=2)
            u = torch.cat([past_u, u], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_abuv = (a, b, u, v) if use_cache else None

        # Exact tiled global causal 2-simplicial attention with online softmax
        out = tiled_simplicial_attention(
            q, a, b, u, v,
            key_valid_mask=attention_mask,
            q_start=q_start,
            block_q=self.block_q,
            block_k=self.block_k,
        )  # [B, H, Q, D]

        out = out.transpose(1, 2).reshape(bsz, seq_len, -1)
        out = self.resid_dropout(self.o_proj(out))
        return out, present_abuv


class FeedForward(nn.Module):
    def __init__(self, config: FoldMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MOEFeedForward(nn.Module):
    def __init__(self, config: FoldMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)]
        )
        self.n_shared_experts = getattr(config, "n_shared_experts", 0)
        if self.n_shared_experts > 0:
            self.shared_experts = nn.ModuleList(
                [FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(self.n_shared_experts)]
            )
        else:
            self.shared_experts = None
        self.use_aux_free_moe = getattr(config, "use_aux_free_moe", False)
        self.moe_bias_update_speed = getattr(config, "moe_bias_update_speed", 1e-3)
        if self.use_aux_free_moe:
            self.register_buffer("expert_bias", torch.zeros(config.num_experts))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        scores = F.softmax(self.gate(x_flat), dim=-1)
        if self.use_aux_free_moe:
            routing_scores = scores + self.expert_bias.to(scores.dtype)
            _, topk_idx = torch.topk(routing_scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
            topk_weight = scores.gather(-1, topk_idx)
        else:
            topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1:
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                top1 = scores.gather(-1, topk_idx)
                topk_weight = top1 - top1.detach() + 1.0
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = topk_idx == i
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.shared_experts is not None:
            for shared_expert in self.shared_experts:
                y = y + shared_expert(x_flat).to(y.dtype)
        if self.use_aux_free_moe:
            if self.training:
                with torch.no_grad():
                    load_dist = F.one_hot(topk_idx, self.config.num_experts).float().sum(dim=1).mean(dim=0) / self.config.num_experts_per_tok
                    target_load = 1.0 / self.config.num_experts
                    self.expert_bias.add_(self.moe_bias_update_speed * torch.sign(target_load - load_dist.to(self.expert_bias.dtype)))
            self.aux_loss = scores.new_zeros(1).squeeze()
        elif self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)


class FoldMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: FoldMindConfig):
        super().__init__()
        self.layer_id = layer_id
        self.self_attn = SimplicialAttention2D(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        attn_out, present = self.self_attn(
            self.input_layernorm(hidden_states),
            past_abuv=past_key_value,
            use_cache=use_cache,
            attention_mask=attention_mask,
        )
        hidden_states = residual + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present


class FoldMindModel(nn.Module):
    def __init__(self, config: FoldMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.pos_embed = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.omni_encoder = (
            OmniModalEncoder(config.hidden_size, config.image_patch_size, config.video_tube_t)
            if getattr(config, "use_omni_modal", False)
            else None
        )
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([FoldMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        pixel_values=None,
        audio_values=None,
        video_values=None,
        **kwargs,
    ):
        batch_size, text_len = input_ids.shape
        if hasattr(past_key_values, "layers"):
            past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[2] if past_key_values[0] is not None else 0

        text_emb = self.embed_tokens(input_ids)
        prefix_embs = []
        if start_pos == 0 and self.omni_encoder is not None:
            text_emb = text_emb + self.omni_encoder.modality_embed.weight[MOD_TEXT].view(1, 1, -1).to(text_emb.dtype)
            if pixel_values is not None:
                prefix_embs.append(self.omni_encoder.encode_image(pixel_values.to(text_emb.dtype)))
            if audio_values is not None:
                prefix_embs.append(self.omni_encoder.encode_audio(audio_values.to(text_emb.dtype)))
            if video_values is not None:
                prefix_embs.append(self.omni_encoder.encode_video(video_values.to(text_emb.dtype)))

        if prefix_embs:
            media_emb = torch.cat(prefix_embs, dim=1)
            media_len = media_emb.shape[1]
            token_emb = torch.cat([media_emb, text_emb], dim=1)
            if attention_mask is not None:
                media_mask = torch.ones((batch_size, media_len), device=attention_mask.device, dtype=attention_mask.dtype)
                attention_mask = torch.cat([media_mask, attention_mask], dim=1)
        else:
            media_len = 0
            token_emb = text_emb

        seq_length = token_emb.shape[1]
        if start_pos + seq_length > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length {start_pos + seq_length} exceeds max_position_embeddings={self.config.max_position_embeddings}"
            )

        pos_ids = torch.arange(start_pos, start_pos + seq_length, device=input_ids.device).unsqueeze(0)
        hidden_states = self.dropout(token_emb + self.pos_embed(pos_ids))

        presents = []
        for layer, past_kv in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                past_key_value=past_kv,
                use_cache=use_cache,
                attention_mask=attention_mask,
            )
            presents.append(present)

        hidden_states = self.norm(hidden_states)
        aux_loss = sum(
            [l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)],
            hidden_states.new_zeros(1).squeeze(),
        )
        return hidden_states, presents, aux_loss


class FoldMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = FoldMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: FoldMindConfig = None):
        self.config = config or FoldMindConfig()
        super().__init__(self.config)
        self.model = FoldMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings:
            self.model.embed_tokens.weight = self.lm_head.weight
        self.post_init()

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        validate_simplicial_state_dict(state_dict, source="state_dict")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def save_zstd(self, path: str, mode: str = "bf16_shuffle", zstd_level: int = 9) -> int:
        return save_zstd_checkpoint(self.state_dict(), path, mode=mode, zstd_level=zstd_level)

    @classmethod
    def load_zstd(cls, config: FoldMindConfig, path: str, device: str = "cpu"):
        model = cls(config)
        sd = load_zstd_checkpoint(path)
        validate_simplicial_state_dict(sd, source=path)
        model.load_state_dict(sd, strict=True)
        return model.to(device)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        logits_to_keep=0,
        labels=None,
        pixel_values=None,
        audio_values=None,
        video_values=None,
        **kwargs,
    ):
        hidden_states, past_key_values, aux_loss = self.model(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            pixel_values=pixel_values,
            audio_values=audio_values,
            video_values=video_values,
            **kwargs,
        )
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            # Align labels with text suffix if media prefix tokens were prepended
            media_len = logits.size(1) - labels.size(1)
            text_logits = logits[:, media_len:, :] if media_len > 0 else logits
            x, y = text_logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(
            loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states
        )

    @torch.inference_mode()
    def generate(
        self,
        inputs=None,
        attention_mask=None,
        max_new_tokens=256,
        temperature=0.85,
        top_p=0.85,
        top_k=50,
        eos_token_id=2,
        streamer=None,
        use_cache=True,
        num_return_sequences=1,
        do_sample=True,
        repetition_penalty=1.0,
        **kwargs,
    ):
        if do_sample and not 0 < temperature < math.inf:
            raise ValueError("Sampling temperature must be finite and positive")
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer:
            streamer.put(input_ids.cpu())

        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[2] if past_key_values else 0
            if past_len >= self.config.max_position_embeddings:
                break
            step_ids = input_ids[:, past_len:]
            outputs = self.forward(step_ids, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=use_cache, **kwargs)
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i])
                    score = logits[i, seen]
                    logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if do_sample and top_k > 0:
                k_eff = min(top_k, logits.size(-1))
                logits[logits < torch.topk(logits, k_eff)[0][..., -1, None]] = -float("inf")
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float("inf")
            next_token = (
                torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
                if do_sample
                else torch.argmax(logits, dim=-1, keepdim=True)
            )
            if eos_token_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token
                )
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            if attention_mask is not None:
                # Newly generated tokens are valid (1) unless sequence already finished
                new_mask = (~finished).to(attention_mask.dtype).unsqueeze(-1)
                attention_mask = torch.cat([attention_mask, new_mask], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer:
                streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all():
                    break
        if streamer:
            streamer.end()
        if kwargs.get("return_kv"):
            return {"generated_ids": input_ids, "past_kv": past_key_values}
        return input_ids

    @torch.inference_mode()
    def generate_stream(
        self,
        inputs,
        tokenizer,
        attention_mask=None,
        max_new_tokens=256,
        temperature=0.85,
        top_p=0.85,
        top_k=50,
        eos_token_id=2,
        do_sample=False,
        repetition_penalty=1.0,
        registry=None,
        budget=None,
        stream_mode="text",
        chunk_size=4096,
        cancel_event=None,
        store_output_handles=False,
        logits_processor=None,
        initial_past_key_values=None,
        out_cache_holder=None,
        stats=None,
    ):
        """
        Real dual-stream autoregressive generation integrated with Instructional Decoding.
        - Model Stream: compact tokens only (prompt + free text + compact <|inst_begin|>...<|inst_end|>).
          Expanded output NEVER re-enters model_ids, prefill, or AB-UV cache.
        - User Stream: yields expanded UTF-8 text chunks (stream_mode='text') or versioned
          compact wire frames (stream_mode='compact') with pull-based backpressure & cancellation.
        """
        import time

        if inputs.shape[0] != 1:
            raise ValueError("generate_stream expects batch_size=1; use generate() for batched raw decoding")

        reg = registry if registry is not None else BufferRegistry()
        bgt = budget if budget is not None else ExecutionBudget()
        executor = DualStreamExecutor(
            registry=reg,
            budget=bgt,
            mode=stream_mode,
            chunk_size=chunk_size,
            cancel_event=cancel_event,
            store_output_handles=store_output_handles,
        )

        t_start = time.perf_counter()
        ttft_ms = None
        prompt_len = int(inputs.shape[1])
        input_ids = inputs
        attn_mask = attention_mask
        past_key_values = initial_past_key_values
        prefix_hit = int(past_key_values[0][0].shape[2]) if past_key_values is not None else 0
        if prefix_hit >= prompt_len:
            raise ValueError(f"initial_past_key_values len ({prefix_hit}) must be < prompt_len ({prompt_len})")
        gen_token_ids = []
        gen_top1_probs = []
        gen_entropies = []
        prev_decoded = ""
        model_processed_tokens = 0
        cancelled = False

        try:
            for step in range(max_new_tokens):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                past_len = past_key_values[0][0].shape[2] if past_key_values else 0
                if past_len >= self.config.max_position_embeddings:
                    break

                step_ids = input_ids[:, past_len:]
                model_processed_tokens += int(step_ids.shape[1])
                outputs = self.forward(
                    step_ids,
                    attention_mask=attn_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                if step == 0 and out_cache_holder is not None and outputs.past_key_values is not None:
                    out_cache_holder["prompt_past_abuv"] = outputs.past_key_values
                logits = outputs.logits[:, -1]
                if logits_processor is not None:
                    logits = logits_processor(step, input_ids, logits)

                # Track calibration stats (top-1 prob & entropy) before sampling
                probs_cal = F.softmax(logits.float(), dim=-1)
                top1_p = float(probs_cal.max(dim=-1).values.item())
                ent = float(-(probs_cal * torch.log(probs_cal.clamp(min=1e-12))).sum(dim=-1).item())
                gen_top1_probs.append(top1_p)
                gen_entropies.append(ent)

                if repetition_penalty != 1.0 and gen_token_ids:
                    recent_seen = torch.tensor(list(set(gen_token_ids[-24:])), dtype=torch.long, device=logits.device)
                    score = logits[0, recent_seen]
                    logits[0, recent_seen] = torch.where(
                        score > 0, score / repetition_penalty, score * repetition_penalty
                    )

                if do_sample:
                    logits = logits / max(temperature, 1e-6)
                    if top_k > 0:
                        k_eff = min(top_k, logits.size(-1))
                        logits[logits < torch.topk(logits, k_eff)[0][..., -1, None]] = -float("inf")
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                        mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                        logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float("inf")
                    next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)

                tok_id = int(next_token.item())
                past_key_values = outputs.past_key_values

                if eos_token_id is not None and tok_id == eos_token_id:
                    break

                input_ids = torch.cat([input_ids, next_token], dim=-1)
                if attn_mask is not None:
                    attn_mask = torch.cat([attn_mask, attn_mask.new_ones((1, 1))], dim=-1)
                gen_token_ids.append(tok_id)

                # Incremental BPE decode delta (handles multi-byte UTF-8 tokens cleanly)
                cur_decoded = tokenizer.decode(gen_token_ids, skip_special_tokens=False)
                if cur_decoded.endswith("\ufffd"):
                    continue
                delta = cur_decoded[len(prev_decoded) :]
                prev_decoded = cur_decoded

                for out_chunk in executor.feed_model_text(delta):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    yield out_chunk

            if not cancelled:
                # Flush any remaining buffered text
                final_decoded = tokenizer.decode(gen_token_ids, skip_special_tokens=False)
                if len(final_decoded) > len(prev_decoded):
                    for out_chunk in executor.feed_model_text(final_decoded[len(prev_decoded) :]):
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        yield out_chunk
                for out_chunk in executor.finish():
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    yield out_chunk
        except ProgramCancelledError:
            cancelled = True
        finally:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            cache_len = int(past_key_values[0][0].shape[2]) if past_key_values else 0
            if stats is not None:
                stats.update({
                    "prompt_tokens": prompt_len,
                    "prefix_cache_hit_tokens": prefix_hit,
                    "model_generated_tokens": len(gen_token_ids),
                    "model_processed_tokens": model_processed_tokens,
                    "cache_seq_len": cache_len,
                    "expanded_bytes": executor.total_expanded_bytes,
                    "wire_bytes": executor.total_wire_bytes,
                    "programs_executed": executor.programs_executed,
                    "first_top1_prob": gen_top1_probs[0] if gen_top1_probs else 0.0,
                    "first_entropy": gen_entropies[0] if gen_entropies else 10.0,
                    "mean_top1_prob": sum(gen_top1_probs) / max(1, len(gen_top1_probs)),
                    "min_top1_prob": min(gen_top1_probs) if gen_top1_probs else 0.0,
                    "mean_entropy": sum(gen_entropies) / max(1, len(gen_entropies)),
                    "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                    "total_ms": total_ms,
                    "cancelled": cancelled,
                })


# Aliases for trainer/eval scripts (all point exclusively to the 2-Simplicial architecture)
MiniMindConfig = FoldMindConfig
MiniMindBlock = FoldMindBlock
MiniMindModel = FoldMindModel
MiniMindForCausalLM = FoldMindForCausalLM
