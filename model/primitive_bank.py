"""
Orthogonal RISC Differentiable Primitive Function Bank v2:
Load -> Execute (12-Op Orthogonal ALU) -> Store (Persistent Register File) Pipeline.

Decouples Register Read/Write from ALU Routing so that in a SINGLE loop iteration,
the model can:
  1. LOAD:    Read operand candidates (r_a, r_b) from the persistent Register File R
              and gate-select between hidden-state projections and register values.
  2. EXECUTE: Route to one of 12 orthogonal deterministic primitives (or NO_OP):
              0: NO_OP, 1: MUL, 2: SAFE_DIV, 3: FLOOR, 4: MOD, 5: MAX,
              6: CMP_GT, 7: CMP_EQ, 8: SELECT, 9: XOR, 10: CUMSUM, 11: SHIFT.
  3. STORE:   Parallel gated write-back of the ALU result into the Register File R
              for subsequent loop iterations.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PRIMITIVE_NAMES = (
    "NO_OP",
    "MUL",
    "SAFE_DIV",
    "FLOOR",
    "MOD",
    "MAX",
    "CMP_GT",
    "CMP_EQ",
    "SELECT",
    "XOR",
    "CUMSUM",
    "SHIFT",
)

IDX_NO_OP = 0


def _safe_div(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    sign_b = torch.where(b >= 0, torch.ones_like(b), -torch.ones_like(b))
    denom = torch.where(b.abs() < eps, sign_b * eps, b)
    return (a / denom).clamp(-50.0, 50.0)


def _ste_floor(a: torch.Tensor) -> torch.Tensor:
    return torch.floor(a).detach() + (a - a.detach())


def _ste_mod(a: torch.Tensor, b: torch.Tensor, eps: float = 0.5) -> torch.Tensor:
    b_pos = b.abs().clamp(min=eps)
    q = torch.floor(a / b_pos)
    exact_mod = a - b_pos * q
    smooth = a - b_pos * q.detach()
    return exact_mod.detach() + (smooth - smooth.detach())


class PrimitiveFunctionBank(nn.Module):
    """
    3-Stage Differentiable Neural-CPU Unit: LOAD -> EXECUTE (12-Op ALU) -> STORE.
    Zero-initialized output projection + high initial NO_OP bias ensures zero degradation
    on pure language modeling while enabling exact multi-step algorithmic offloading.
    """

    def __init__(
        self,
        hidden_size: int,
        primitive_dim: int = 32,
        num_registers: int = 4,
        call_cost_coef: float = 1e-3,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.primitive_dim = primitive_dim
        self.num_registers = num_registers
        self.num_primitives = len(PRIMITIVE_NAMES)
        self.call_cost_coef = call_cost_coef

        # Stage 1 (LOAD): hidden operands (h_a, h_b, cond) + 2 read addresses + 2 source gates
        self.arg_proj = nn.Linear(hidden_size, 3 * primitive_dim, bias=True)
        self.reg_addr_proj = nn.Linear(hidden_size, 3 * num_registers + 3, bias=True)
        # Layout of reg_addr_proj:
        #   [0 : N]       -> read_a addr logits
        #   [N : 2N]      -> read_b addr logits
        #   [2N : 3N]     -> write addr logits
        #   [3N]          -> src_gate_a (0=hidden, 1=register)
        #   [3N + 1]      -> src_gate_b (0=hidden, 1=register)
        #   [3N + 2]      -> write_gate (0=keep reg, 1=overwrite with ALU result)
        nn.init.zeros_(self.reg_addr_proj.bias)
        with torch.no_grad():
            self.reg_addr_proj.bias[3 * num_registers + 2] = -1.0  # conservative initial writes

        # Stage 2 (EXECUTE): Orthogonal ALU router (high initial NO_OP bias -> quiet on prose)
        self.router = nn.Linear(hidden_size, self.num_primitives, bias=True)
        nn.init.zeros_(self.router.bias)
        with torch.no_grad():
            self.router.bias[IDX_NO_OP] = 2.0

        # Output projection (zero-init -> exact identity residual perturbation at step 0)
        self.out_norm_weight = nn.Parameter(torch.ones(primitive_dim))
        self.rms_norm_eps = rms_norm_eps
        self.out_proj = nn.Linear(primitive_dim, hidden_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        self.aux_loss = None
        self.last_call_stats = None

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.rms_norm_eps)
        return (self.out_norm_weight * rms.float()).type_as(x)

    def _load_and_execute(self, x: torch.Tensor, reg_state: torch.Tensor):
        bsz, seq_len, _ = x.shape
        n_reg = self.num_registers

        # --- Stage 1: LOAD ---
        args = self.arg_proj(x).float()
        h_a, h_b, c_logit = args.chunk(3, dim=-1)  # each [B, S, D]
        c = torch.sigmoid(c_logit)

        ctrl = self.reg_addr_proj(x).float()
        read_a_w = F.softmax(ctrl[..., :n_reg], dim=-1)
        read_b_w = F.softmax(ctrl[..., n_reg : 2 * n_reg], dim=-1)
        write_w = F.softmax(ctrl[..., 2 * n_reg : 3 * n_reg], dim=-1)
        src_g_a = torch.sigmoid(ctrl[..., 3 * n_reg : 3 * n_reg + 1])
        src_g_b = torch.sigmoid(ctrl[..., 3 * n_reg + 1 : 3 * n_reg + 2])
        write_g = torch.sigmoid(ctrl[..., 3 * n_reg + 2 : 3 * n_reg + 3])

        r_a = (read_a_w.unsqueeze(-1) * reg_state).sum(dim=-2)  # [B, S, D]
        r_b = (read_b_w.unsqueeze(-1) * reg_state).sum(dim=-2)  # [B, S, D]

        a = (1.0 - src_g_a) * h_a + src_g_a * r_a
        b = (1.0 - src_g_b) * h_b + src_g_b * r_b

        # --- Stage 2: EXECUTE (12 Orthogonal Primitives) ---
        cumsum_val = torch.cumsum(a, dim=1) / math.sqrt(max(seq_len, 1))
        shift_val = F.pad(a[:, :-1, :], (0, 0, 1, 0))
        pa, pb = torch.sigmoid(a), torch.sigmoid(b)
        xor_val = pa + pb - 2.0 * pa * pb

        op_outs = torch.stack(
            [
                torch.zeros_like(a),                               # 0: NO_OP
                (a * b).clamp(-50.0, 50.0),                        # 1: MUL
                _safe_div(a, b),                                   # 2: SAFE_DIV
                _ste_floor(a),                                     # 3: FLOOR
                _ste_mod(a, b),                                    # 4: MOD
                torch.maximum(a, b),                               # 5: MAX
                torch.sigmoid(4.0 * (a - b)),                      # 6: CMP_GT
                torch.exp(-4.0 * (a - b).pow(2).clamp(max=10.0)),  # 7: CMP_EQ
                c * a + (1.0 - c) * b,                             # 8: SELECT
                xor_val,                                           # 9: XOR
                cumsum_val,                                        # 10: CUMSUM
                shift_val,                                         # 11: SHIFT
            ],
            dim=-2,
        )  # [B, S, K, D]

        return op_outs, write_w, write_g, src_g_a, src_g_b

    def forward(self, x: torch.Tensor, reg_state: torch.Tensor = None):
        bsz, seq_len, _ = x.shape
        if reg_state is None:
            reg_state = torch.zeros(
                (bsz, seq_len, self.num_registers, self.primitive_dim),
                device=x.device,
                dtype=torch.float32,
            )

        router_logits = self.router(x).float()
        probs = F.softmax(router_logits, dim=-1)
        call_prob = 1.0 - probs[..., IDX_NO_OP]  # [B, S]

        if self.training:
            op_outs, write_w, write_g, src_g_a, src_g_b = self._load_and_execute(x, reg_state)
            res = (probs.unsqueeze(-1) * op_outs).sum(dim=-2)  # [B, S, D]

            # --- Stage 3: STORE (gated write-back modulated by active ALU call) ---
            eff_write = (write_g * call_prob.unsqueeze(-1)) * write_w  # [B, S, N_reg]
            new_reg_state = (1.0 - eff_write.unsqueeze(-1)) * reg_state + eff_write.unsqueeze(-1) * res.unsqueeze(-2)

            out = self.out_proj(self._norm(res.to(x.dtype)))
            self.aux_loss = (self.call_cost_coef * call_prob.mean()).to(x.dtype)
            reg_read_rate = (0.5 * (src_g_a + src_g_b)).mean().item()
            reg_write_rate = (write_g * call_prob.unsqueeze(-1)).mean().item()
        else:
            top_idx = router_logits.argmax(dim=-1)  # [B, S]
            active_mask = top_idx != IDX_NO_OP
            new_reg_state = reg_state
            reg_read_rate = 0.0
            reg_write_rate = 0.0
            if active_mask.any():
                op_outs, write_w, write_g, src_g_a, src_g_b = self._load_and_execute(x, reg_state)
                gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, self.primitive_dim)
                res = op_outs.gather(dim=-2, index=gather_idx).squeeze(-2)
                active_f = active_mask.float().unsqueeze(-1)
                eff_write = (write_g * active_f) * write_w
                new_reg_state = (1.0 - eff_write.unsqueeze(-1)) * reg_state + eff_write.unsqueeze(-1) * res.unsqueeze(-2)
                out = self.out_proj(self._norm(res.to(x.dtype))) * active_f.to(x.dtype)
                reg_read_rate = (0.5 * (src_g_a + src_g_b) * active_f).mean().item()
                reg_write_rate = (write_g * active_f).mean().item()
            else:
                out = torch.zeros_like(x)
            self.aux_loss = x.new_zeros(())

        with torch.no_grad():
            top_idx = probs.argmax(dim=-1)
            call_rate = (top_idx != IDX_NO_OP).float().mean().item()
            mean_probs = probs.mean(dim=(0, 1)).detach().cpu().tolist()
            self.last_call_stats = {
                "call_rate": call_rate,
                "soft_call_rate": call_prob.mean().item(),
                "reg_read_rate": round(reg_read_rate, 4),
                "reg_write_rate": round(reg_write_rate, 4),
                "op_probs": {name: round(p, 4) for name, p in zip(PRIMITIVE_NAMES, mean_probs)},
            }

        return out, new_reg_state
