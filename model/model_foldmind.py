import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from model.primitive_bank import PrimitiveFunctionBank
from model.zstd_compression import (
    LZPointerEmbedding,
    deduplicate_model_weights,
    save_zstd_checkpoint,
    load_zstd_checkpoint,
)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class FoldMindConfig(PretrainedConfig):
    model_type = "foldmind"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)
        self.n_shared_experts = kwargs.get("n_shared_experts", 0)
        self.use_aux_free_moe = kwargs.get("use_aux_free_moe", False)
        self.moe_bias_update_speed = kwargs.get("moe_bias_update_speed", 1e-3)
        ### NanoMind architecture extensions (all default off for MiniMind compatibility)
        self.use_gated_attn = kwargs.get("use_gated_attn", False)
        self.use_value_residual = kwargs.get("use_value_residual", False)
        self.use_resid_lambdas = kwargs.get("use_resid_lambdas", False)
        self.logit_softcap = kwargs.get("logit_softcap", 0.0)
        ### Looped Transformer (Recurrent-Depth with Learned Halting)
        self.use_looped_transformer = kwargs.get("use_looped_transformer", False)
        self.num_prelude_layers = kwargs.get("num_prelude_layers", 1)
        self.num_loop_layers = kwargs.get("num_loop_layers", 2)
        self.num_coda_layers = kwargs.get("num_coda_layers", 1)
        self.max_loops = kwargs.get("max_loops", 4)
        self.loop_prior_prob = kwargs.get("loop_prior_prob", 0.35)
        self.ponder_loss_coef = kwargs.get("ponder_loss_coef", 0.01)
        self.halt_entropy_coef = kwargs.get("halt_entropy_coef", 0.005)
        self.loop_input_injection = kwargs.get("loop_input_injection", True)
        self.loop_halt_threshold = kwargs.get("loop_halt_threshold", 0.5)
        self.loop_use_ponder_loss = kwargs.get("loop_use_ponder_loss", True)
        ### Differentiable Primitive Function Bank (Neural-Symbolic Functional Routing + Register File)
        self.use_primitive_bank = kwargs.get("use_primitive_bank", False)
        self.primitive_dim = kwargs.get("primitive_dim", 32)
        self.num_registers = kwargs.get("num_registers", 4)
        self.primitive_call_cost = kwargs.get("primitive_call_cost", 1e-3)
        ### Input LZ77 Compression & Runtime Shared-Basis Weight Deduplication
        self.use_lz_input = kwargs.get("use_lz_input", False)
        self.use_shared_basis = kwargs.get("use_shared_basis", False)
        self.shared_basis_rank = kwargs.get("shared_basis_rank", 32)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

class Attention(nn.Module):
    def __init__(self, config: FoldMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.use_gated_attn = getattr(config, "use_gated_attn", False)
        if self.use_gated_attn:
            self.gate_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.use_value_residual = getattr(config, "use_value_residual", False)
        if self.use_value_residual:
            self.v_res_lambda = nn.Parameter(torch.tensor(0.0))
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None, v_first=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        if self.use_value_residual:
            if v_first is None:
                v_first = xv
            else:
                lam = torch.sigmoid(self.v_res_lambda).to(xv.dtype)
                xv = (1.0 - lam) * xv + lam * v_first
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        if self.use_gated_attn:
            output = output * torch.sigmoid(self.gate_proj(x))
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv, v_first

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
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.n_shared_experts = getattr(config, "n_shared_experts", 0)
        if self.n_shared_experts > 0:
            self.shared_experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(self.n_shared_experts)])
        else:
            self.shared_experts = None
        self.use_aux_free_moe = getattr(config, "use_aux_free_moe", False)
        self.moe_bias_update_speed = getattr(config, "moe_bias_update_speed", 1e-3)
        if self.use_aux_free_moe:
            self.register_buffer("expert_bias", torch.zeros(config.num_experts))
        self.last_expert_load = None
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
                topk_weight = top1 - top1.detach() + 1.0 # k=1: 1.0 forward on purpose, gradient via straight-through
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.shared_experts is not None:
            for shared_expert in self.shared_experts:
                y = y + shared_expert(x_flat).to(y.dtype)
        with torch.no_grad():
            load_dist = F.one_hot(topk_idx, self.config.num_experts).float().sum(dim=1).mean(dim=0) / self.config.num_experts_per_tok
            self.last_expert_load = load_dist.detach()
        if self.use_aux_free_moe:
            if self.training:
                with torch.no_grad():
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
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)
        self.use_primitive_bank = getattr(config, "use_primitive_bank", False)
        if self.use_primitive_bank:
            self.primitive_bank = PrimitiveFunctionBank(
                hidden_size=config.hidden_size,
                primitive_dim=getattr(config, "primitive_dim", 32),
                num_registers=getattr(config, "num_registers", 4),
                call_cost_coef=getattr(config, "primitive_call_cost", 1e-3),
                rms_norm_eps=config.rms_norm_eps,
            )
        else:
            self.primitive_bank = None
        self.use_resid_lambdas = getattr(config, "use_resid_lambdas", False)
        if self.use_resid_lambdas:
            self.resid_lambda = nn.Parameter(torch.tensor(1.0))
            self.x0_lambda = nn.Parameter(torch.tensor(0.0))

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None, v_first=None, x0=None, reg_state=None):
        if self.use_resid_lambdas and x0 is not None:
            hidden_states = self.resid_lambda.to(hidden_states.dtype) * hidden_states + self.x0_lambda.to(hidden_states.dtype) * x0
        residual = hidden_states
        hidden_states, present_key_value, v_first = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask, v_first=v_first
        )
        hidden_states += residual
        h_norm = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp(h_norm)
        if self.primitive_bank is not None:
            prim_out, reg_state = self.primitive_bank(h_norm, reg_state=reg_state)
            mlp_out = mlp_out + prim_out
        hidden_states = hidden_states + mlp_out
        return hidden_states, present_key_value, v_first, reg_state

class FoldMindModel(nn.Module):
    def __init__(self, config: FoldMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lz_ptr_embed = LZPointerEmbedding(config.hidden_size) if getattr(config, "use_lz_input", False) else None
        self.dropout = nn.Dropout(config.dropout)
        self.use_looped_transformer = getattr(config, "use_looped_transformer", False)

        if self.use_looped_transformer:
            self.prelude_layers = nn.ModuleList([FoldMindBlock(l, config) for l in range(config.num_prelude_layers)])
            self.loop_layers = nn.ModuleList([FoldMindBlock(l, config) for l in range(config.num_loop_layers)])
            self.coda_layers = nn.ModuleList([FoldMindBlock(l, config) for l in range(config.num_coda_layers)])
            self.layers = nn.ModuleList(list(self.prelude_layers) + list(self.loop_layers) + list(self.coda_layers))
            self.loop_step_embed = nn.Embedding(config.max_loops, config.hidden_size)
            nn.init.normal_(self.loop_step_embed.weight, mean=0.0, std=0.02)
            self.loop_input_gate = nn.Parameter(torch.tensor(0.5))
            self.halt_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.halt_head = nn.Linear(config.hidden_size, 1, bias=True)
            nn.init.zeros_(self.halt_head.weight)
            nn.init.constant_(self.halt_head.bias, -0.5)
        else:
            self.layers = nn.ModuleList([FoldMindBlock(l, config) for l in range(self.num_hidden_layers)])

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)
        self.last_loop_states = None
        self.last_halt_probs = None
        self.last_loop_stats = None

    def _compute_ponder_kl(self, halt_probs: torch.Tensor) -> torch.Tensor:
        """KL(halt_probs || truncated Geometric(lambda_p)) averaged over batch and sequence."""
        max_loops = halt_probs.size(-1)
        lam = float(self.config.loop_prior_prob)
        steps = torch.arange(max_loops, device=halt_probs.device, dtype=torch.float32)
        prior = ((1.0 - lam) ** steps) * lam
        prior[-1] = (1.0 - lam) ** (max_loops - 1)
        prior = (prior / prior.sum()).clamp(min=1e-8)
        p = halt_probs.float().clamp(min=1e-8)
        kl = (p * (torch.log(p) - torch.log(prior))).sum(dim=-1)
        return kl.mean()

    def _forward_looped(self, hidden_states, position_embeddings, past_key_values, use_cache, attention_mask):
        bsz, seq_len, _ = hidden_states.shape
        x0 = hidden_states
        total_slots = self.config.num_prelude_layers + self.config.max_loops * self.config.num_loop_layers + self.config.num_coda_layers
        past_key_values = past_key_values or [None] * total_slots
        presents = [None] * total_slots
        aux_loss = hidden_states.new_zeros(1).squeeze()
        v_first = None
        reg_state = None
        slot = 0

        # 1. Prelude layers
        for layer in self.prelude_layers:
            hidden_states, present, v_first, reg_state = layer(
                hidden_states, position_embeddings,
                past_key_value=past_key_values[slot], use_cache=use_cache,
                attention_mask=attention_mask, v_first=v_first, x0=x0, reg_state=reg_state
            )
            presents[slot] = present
            if isinstance(layer.mlp, MOEFeedForward):
                aux_loss = aux_loss + layer.mlp.aux_loss
            if layer.primitive_bank is not None and layer.primitive_bank.aux_loss is not None:
                aux_loss = aux_loss + layer.primitive_bank.aux_loss
            slot += 1

        # 2. Recurrent Core with Differentiable Halting (PonderNet / Adaptive Depth)
        h_in = hidden_states
        max_loops = self.config.max_loops
        remaining_prob = torch.ones((bsz, seq_len), device=hidden_states.device, dtype=torch.float32)
        cum_halt = torch.zeros((bsz, seq_len), device=hidden_states.device, dtype=torch.float32)
        halt_probs_list = []
        loop_states = []
        loop_regs = []
        early_exit_allowed = (not self.training) and (not use_cache)
        steps_executed = 0

        for t in range(max_loops):
            step_idx = min(t, self.loop_step_embed.num_embeddings - 1)
            step_emb = self.loop_step_embed.weight[step_idx].to(hidden_states.dtype).view(1, 1, -1)
            if t == 0:
                curr = h_in + step_emb
            elif self.config.loop_input_injection:
                inj = torch.sigmoid(self.loop_input_gate).to(hidden_states.dtype)
                curr = hidden_states + inj * h_in + step_emb
            else:
                curr = hidden_states + step_emb

            for layer in self.loop_layers:
                curr, present, v_first, reg_state = layer(
                    curr, position_embeddings,
                    past_key_value=past_key_values[slot], use_cache=use_cache,
                    attention_mask=attention_mask, v_first=v_first, x0=x0, reg_state=reg_state
                )
                presents[slot] = present
                if isinstance(layer.mlp, MOEFeedForward):
                    aux_loss = aux_loss + layer.mlp.aux_loss / max_loops
                if layer.primitive_bank is not None and layer.primitive_bank.aux_loss is not None:
                    aux_loss = aux_loss + layer.primitive_bank.aux_loss / max_loops
                slot += 1

            hidden_states = curr
            steps_executed = t + 1

            # Predict halting probability lambda_t in (0, 1) per token
            halt_logit = self.halt_head(self.halt_norm(hidden_states)).squeeze(-1).float()
            lam_t = torch.sigmoid(halt_logit)
            if t == max_loops - 1:
                p_t = remaining_prob
            else:
                p_t = remaining_prob * lam_t
                remaining_prob = remaining_prob * (1.0 - lam_t)

            halt_probs_list.append(p_t)
            loop_states.append(hidden_states)
            loop_regs.append(reg_state)
            cum_halt = cum_halt + p_t

            # Inference early exit when all tokens have exceeded halt threshold
            if early_exit_allowed and torch.all(cum_halt >= self.config.loop_halt_threshold):
                if t < max_loops - 1:
                    halt_probs_list[-1] = halt_probs_list[-1] + remaining_prob
                break

        halt_probs = torch.stack(halt_probs_list, dim=-1)  # [B, S, steps_executed]
        # Normalize numerically
        halt_probs = halt_probs / halt_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        # 3. Coda layers
        coda_slot_start = self.config.num_prelude_layers + max_loops * self.config.num_loop_layers
        if self.training and self.config.loop_use_ponder_loss:
            # Apply coda + final norm to each loop depth state for PonderNet expected loss
            normed_loop_states = []
            for h_t, r_t in zip(loop_states, loop_regs):
                cur_h, cur_r = h_t, r_t
                for idx_c, layer in enumerate(self.coda_layers):
                    cur_h, _, _, cur_r = layer(
                        cur_h, position_embeddings,
                        past_key_value=None, use_cache=False,
                        attention_mask=attention_mask, v_first=v_first, x0=x0, reg_state=cur_r
                    )
                    if isinstance(layer.mlp, MOEFeedForward):
                        aux_loss = aux_loss + layer.mlp.aux_loss / len(loop_states)
                normed_loop_states.append(self.norm(cur_h))
            self.last_loop_states = normed_loop_states
            # Expected hidden state for returned logits
            stacked = torch.stack(normed_loop_states, dim=-2)  # [B, S, T, H]
            out_hidden = (stacked * halt_probs.to(stacked.dtype).unsqueeze(-1)).sum(dim=-2)
        else:
            self.last_loop_states = None
            stacked = torch.stack(loop_states, dim=-2)  # [B, S, T, H]
            out_hidden = (stacked * halt_probs.to(stacked.dtype).unsqueeze(-1)).sum(dim=-2)
            slot = coda_slot_start
            cur_r = reg_state
            for layer in self.coda_layers:
                out_hidden, present, v_first, cur_r = layer(
                    out_hidden, position_embeddings,
                    past_key_value=past_key_values[slot], use_cache=use_cache,
                    attention_mask=attention_mask, v_first=v_first, x0=x0, reg_state=cur_r
                )
                presents[slot] = present
                if isinstance(layer.mlp, MOEFeedForward):
                    aux_loss = aux_loss + layer.mlp.aux_loss
                slot += 1
            out_hidden = self.norm(out_hidden)

        self.last_halt_probs = halt_probs
        with torch.no_grad():
            depth_idx = torch.arange(1, halt_probs.size(-1) + 1, device=halt_probs.device, dtype=torch.float32)
            token_depths = (halt_probs * depth_idx).sum(dim=-1)
            self.last_loop_stats = {
                "mean_depth": token_depths.mean().item(),
                "std_depth": token_depths.std().item(),
                "min_depth": token_depths.min().item(),
                "max_depth": token_depths.max().item(),
                "steps_executed": steps_executed,
                "halt_dist": halt_probs.mean(dim=(0, 1)).detach().cpu().tolist(),
            }

        if self.training and self.config.ponder_loss_coef > 0:
            ponder_kl = self._compute_ponder_kl(halt_probs)
            aux_loss = aux_loss + self.config.ponder_loss_coef * ponder_kl.to(aux_loss.dtype)
        if self.training and getattr(self.config, "halt_entropy_coef", 0.0) > 0:
            p = halt_probs.float().clamp(min=1e-8)
            halt_ent = -(p * torch.log(p)).sum(dim=-1).mean()
            aux_loss = aux_loss - self.config.halt_entropy_coef * halt_ent.to(aux_loss.dtype)

        return out_hidden, presents, aux_loss

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, lz_offsets=None, lz_lengths=None, **kwargs):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        start_pos = 0
        if past_key_values is not None:
            for kv in past_key_values:
                if kv is not None:
                    start_pos = kv[0].shape[1]
                    break
        hidden_states = self.embed_tokens(input_ids)
        if self.lz_ptr_embed is not None and lz_offsets is not None and lz_lengths is not None:
            hidden_states = self.lz_ptr_embed(hidden_states, lz_offsets, lz_lengths)
        hidden_states = self.dropout(hidden_states)
        x0 = hidden_states
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])

        if self.use_looped_transformer:
            return self._forward_looped(hidden_states, position_embeddings, past_key_values, use_cache, attention_mask)

        past_key_values = past_key_values or [None] * len(self.layers)
        presents = []
        v_first = None
        reg_state = None
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present, v_first, reg_state = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask,
                v_first=v_first,
                x0=x0,
                reg_state=reg_state,
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        prim_aux = [l.primitive_bank.aux_loss for l in self.layers if l.primitive_bank is not None and l.primitive_bank.aux_loss is not None]
        if prim_aux:
            aux_loss = aux_loss + sum(prim_aux)
        return hidden_states, presents, aux_loss

    def get_primitive_stats(self):
        stats = [l.primitive_bank.last_call_stats for l in self.layers if l.primitive_bank is not None and l.primitive_bank.last_call_stats is not None]
        if not stats:
            return None
        avg_call = sum(s["call_rate"] for s in stats) / len(stats)
        avg_soft = sum(s["soft_call_rate"] for s in stats) / len(stats)
        avg_r = sum(s.get("reg_read_rate", 0.0) for s in stats) / len(stats)
        avg_w = sum(s.get("reg_write_rate", 0.0) for s in stats) / len(stats)
        avg_ops = {k: round(sum(s["op_probs"][k] for s in stats) / len(stats), 4) for k in stats[0]["op_probs"]}
        return {"call_rate": avg_call, "soft_call_rate": avg_soft, "reg_read_rate": round(avg_r, 4), "reg_write_rate": round(avg_w, 4), "op_probs": avg_ops}

class FoldMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = FoldMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: FoldMindConfig = None):
        self.config = config or FoldMindConfig()
        super().__init__(self.config)
        self.model = FoldMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        self.post_init()
        if getattr(self.config, "use_shared_basis", False):
            deduplicate_model_weights(self.model, rank=getattr(self.config, "shared_basis_rank", 32))

    def save_zstd(self, path: str, mode: str = "int8_zstd", zstd_level: int = 9) -> int:
        """Save model weights with Byte-Shuffle / INT8 + zstd compression and shared-tensor deduplication."""
        return save_zstd_checkpoint(self.state_dict(), path, mode=mode, zstd_level=zstd_level)

    @classmethod
    def load_zstd(cls, config: FoldMindConfig, path: str, device: str = "cpu"):
        """Instantiate model and restore weights from a .zst compressed checkpoint."""
        model = cls(config)
        sd = load_zstd_checkpoint(path)
        model.load_state_dict(sd, strict=False)
        return model.to(device)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, lz_offsets=None, lz_lengths=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(
            input_ids, attention_mask, past_key_values, use_cache,
            lz_offsets=lz_offsets, lz_lengths=lz_lengths, **kwargs
        )
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        softcap = getattr(self.config, "logit_softcap", 0.0)
        if softcap and softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        loss = None
        if labels is not None:
            if (
                getattr(self.config, "use_looped_transformer", False)
                and getattr(self.config, "loop_use_ponder_loss", True)
                and self.model.last_loop_states is not None
                and self.model.last_halt_probs is not None
            ):
                y = labels[..., 1:].contiguous()
                valid_mask = (y != -100).float()
                denom = valid_mask.sum().clamp(min=1.0)
                halt_probs = self.model.last_halt_probs[:, :-1, :]  # [B, S-1, T]
                expected_loss = logits.new_zeros(())
                for t, h_t in enumerate(self.model.last_loop_states):
                    logits_t = self.lm_head(h_t[:, :-1, :])
                    if softcap and softcap > 0.0:
                        logits_t = softcap * torch.tanh(logits_t / softcap)
                    ce_t = F.cross_entropy(
                        logits_t.reshape(-1, logits_t.size(-1)),
                        y.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).view_as(y)
                    expected_loss = expected_loss + (halt_probs[:, :, t].to(ce_t.dtype) * ce_t * valid_mask).sum() / denom
                loss = expected_loss
            else:
                x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
                loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if do_sample and top_k > 0:
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids


# Backward-compatible aliases for upstream MiniMind scripts
MiniMindConfig = FoldMindConfig
MiniMindBlock = FoldMindBlock
MiniMindModel = FoldMindModel
MiniMindForCausalLM = FoldMindForCausalLM