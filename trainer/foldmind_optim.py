"""
NanoMind Optimizers: Muon + AdamW hybrid optimizer (MomentUm Orthogonalized by Newton-Schulz).
Applies Muon to hidden 2D weight matrices and decoupled AdamW to embeddings, lm_head, and 1D params.
"""
import math
import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.
    Uses the quintic iteration coefficients from Keller Jordan's Muon.
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(G.dtype)


class MuonAdamW(Optimizer):
    """
    Hybrid Muon + AdamW optimizer for Transformer models.
    - param_group with `use_muon=True`: updates via Newton-Schulz orthogonalized Nesterov momentum
      with RMS-matched scaling `sqrt(max(1, rows / cols))` and decoupled weight decay.
    - param_group with `use_muon=False`: standard decoupled AdamW.
    """

    def __init__(
        self,
        param_groups,
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas=(0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                lr = group["lr"]
                wd = group["weight_decay"]
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim > 2:
                        g = g.view(g.size(0), -1)

                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update = g.add(buf, alpha=momentum) if nesterov else buf

                    orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    # Scale factor (Kimi K2 / modded-nanogpt convention) to match AdamW RMS
                    scale = 0.2 * math.sqrt(max(orth.size(-2), orth.size(-1)))

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.view_as(p), alpha=-lr * scale)
            else:
                lr = group["lr"]
                wd = group["weight_decay"]
                beta1, beta2 = group["betas"]
                eps = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_c1 = 1.0 - beta1 ** state["step"]
                    bias_c2 = 1.0 - beta2 ** state["step"]
                    step_size = lr / bias_c1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def build_optimizer(
    model: torch.nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    muon_lr_mult: float = 4.0,
):
    """
    Build AdamW or MuonAdamW optimizer with clean parameter grouping.
    In MuonAdamW, hidden 2D weight matrices use Muon with lr * muon_lr_mult,
    while embeddings, lm_head, norms, and scalar lambdas use AdamW with lr.
    """
    if optimizer_name.lower() == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if optimizer_name.lower() == "muon":
        muon_params = []
        adamw_decay_params = []
        adamw_nodecay_params = []
        seen = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed_or_head = (
                ("embed_tokens" in name)
                or ("lm_head" in name)
                or ("halt_head" in name)
                or ("loop_step_embed" in name)
                or ("primitive_bank" in name)
            )
            if p.ndim >= 2 and not is_embed_or_head:
                muon_params.append(p)
            elif p.ndim >= 2:
                adamw_decay_params.append(p)
            else:
                adamw_nodecay_params.append(p)

        param_groups = [
            {
                "params": muon_params,
                "use_muon": True,
                "lr": lr * muon_lr_mult,
                "lr_scale": muon_lr_mult,
                "weight_decay": weight_decay,
            },
            {
                "params": adamw_decay_params,
                "use_muon": False,
                "lr": lr,
                "lr_scale": 1.0,
                "weight_decay": weight_decay,
            },
            {
                "params": adamw_nodecay_params,
                "use_muon": False,
                "lr": lr,
                "lr_scale": 1.0,
                "weight_decay": 0.0,
            },
        ]
        # Filter empty groups
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        return MuonAdamW(param_groups, lr=lr, weight_decay=weight_decay)

    raise ValueError(f"Unsupported optimizer: {optimizer_name}")
