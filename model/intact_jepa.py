"""
INTACT-JEPA Module for FoldMind (2-Simplicial Attention).

Inspired by:
  - INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models (arXiv:2607.26056)
  - LLM-JEPA: Joint-Embedding Predictive Architectures for Language Generalization

Core mechanisms implemented faithfully:
  1. Latent Space Prediction (not raw token reconstruction):
     Encodes prompts/states into an abstract latent z_t via FoldMind's 2-Simplicial backbone,
     ignoring unpredictable surface noise (formatting jitter, harness tags, filler phrasing).
  2. INTACT Four-Slot Isomorphic Grammar (`IntactFourSlotActionLaw`):
     Shared parameters over an identical 4-slot typed input for BOTH local transitions and future goals:
       - Slot 1: Current state `z_t`
       - Slot 2: First-order motion/goal intent `delta`:
           * Local path: `z_{t+1} - z_t`       (ACTIVE gradient on z_{t+1} -> shapes action-recoverable repr)
           * Goal path:  `sg(z_g) - z_t`       (STOP-GRADIENT on z_g -> locks future goal as detached anchor)
       - Slot 3: Matched state-intent interaction `z_t * delta`
       - Slot 4: Previous-action context `e(a_{t-1})`
     Outputs a shared distributional action law p(a | 4-slots) for search-free "Direct Mode" inference.
  3. Forward JEPA World-Model Predictor:
     Predicts next latent `z_hat_{t+1} = Predictor(z_t, e(a_t))` against `sg(z_{t+1})`.
  4. Noise-Invariance + VICReg Anti-Collapse Regularization:
     Pulls noisy/paraphrased input latent `z(x_noisy)` toward `sg(z(x_clean))` while maintaining
     per-dimension variance >= gamma and decorrelating off-diagonal covariance so latents never collapse.
"""
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def vicreg_loss(z: torch.Tensor, var_target: float = 1.0, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    VICReg variance + covariance regularization to prevent representation collapse in JEPA.
    z: [B, D]
    Returns: (var_loss, cov_loss)
    """
    B, D = z.shape
    if B < 2:
        zero = z.new_zeros(())
        return zero, zero

    z_centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(var_target - std).mean()

    cov = (z_centered.T @ z_centered) / max(B - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / D
    return var_loss, cov_loss


class IntactFourSlotActionLaw(nn.Module):
    """
    INTACT Isomorphic Four-Slot Intent-to-Action Head.
    Shared parameters across:
      - Local physical transition path: (z_t, z_{t+1} - z_t, z_t * (z_{t+1} - z_t), prev_act)
      - Future goal anchor path:        (z_t, sg(z_g) - z_t, z_t * (sg(z_g) - z_t), prev_act)
    """

    def __init__(self, latent_dim: int, num_actions: int, hidden_dim: Optional[int] = None):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_actions = num_actions
        hdim = hidden_dim or (latent_dim * 2)

        # Previous-action embedding (+1 index for BOS/no-prev-action)
        self.prev_action_embed = nn.Embedding(num_actions + 1, latent_dim)

        # Shared 4-slot fusion MLP -> distributional action law logits
        self.slot_norm = nn.LayerNorm(latent_dim * 4)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 4, hdim),
            nn.GELU(),
            nn.LayerNorm(hdim),
            nn.Linear(hdim, num_actions),
        )

    def forward_four_slots(
        self,
        z_t: torch.Tensor,
        z_endpoint: torch.Tensor,
        prev_action_id: Optional[torch.Tensor] = None,
        detach_endpoint: bool = False,
    ) -> torch.Tensor:
        """
        Asymmetric Endpoint Gradients:
          - detach_endpoint=False (Local physical successor z_{t+1}): active gradient flows into z_endpoint
          - detach_endpoint=True  (Future goal anchor z_g):           stop-gradient locks z_endpoint as anchor
        """
        ep = z_endpoint.detach() if detach_endpoint else z_endpoint
        delta = ep - z_t
        interaction = z_t * delta

        B = z_t.shape[0]
        if prev_action_id is None:
            prev_action_id = torch.full((B,), self.num_actions, dtype=torch.long, device=z_t.device)
        prev_emb = self.prev_action_embed(prev_action_id)

        slots = torch.cat([z_t, delta, interaction, prev_emb], dim=-1)
        return self.net(self.slot_norm(slots))


class IntactJEPAModule(nn.Module):
    """
    Attaches INTACT-JEPA latent world-model & noise-invariant intent-to-action learning
    onto FoldMindForCausalLM's 2-Simplicial hidden representations.
    """

    def __init__(
        self,
        hidden_size: int,
        latent_dim: int = 128,
        num_actions: int = 8,
        num_salience_heads: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.latent_dim = latent_dim
        self.num_actions = num_actions
        self.num_salience_heads = num_salience_heads

        # Multi-head attention-gated salience pooling: each head latches onto a distinct
        # semantic cue (action verb, target entity, safety flag, etc.) and zeros out noise!
        self.salience_gate = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, num_salience_heads),
        )
        self.head_merge = nn.Linear(hidden_size * num_salience_heads, hidden_size)

        # Online latent projector from 2-Simplicial backbone hidden states
        self.encoder_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # EMA target projector (true JEPA stop-gradient anchor for stable latent targets)
        self.target_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.target_proj.load_state_dict(self.encoder_proj.state_dict())
        for p in self.target_proj.parameters():
            p.requires_grad = False

        # Learned goal-prototype bank (for search-free direct inference when explicit z_g is not given)
        self.goal_query_net = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Forward JEPA transition predictor: (z_t, action) -> z_hat_{t+1}
        self.action_embed = nn.Embedding(num_actions, latent_dim)
        self.forward_predictor = nn.Sequential(
            nn.LayerNorm(latent_dim * 2),
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

        # INTACT Isomorphic Four-Slot Action Law
        self.action_law = IntactFourSlotActionLaw(latent_dim=latent_dim, num_actions=num_actions)

    @torch.no_grad()
    def update_ema(self, decay: float = 0.99):
        """Update stop-gradient EMA target projector from online encoder_proj."""
        for p_ema, p_on in zip(self.target_proj.parameters(), self.encoder_proj.parameters()):
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)

    def _salience_pool_vec(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = hidden_states.float()  # [B, L, H]
        scores = self.salience_gate(h)  # [B, L, K]
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
        weights = torch.softmax(scores, dim=1)  # [B, L, K]
        # [B, K, L] @ [B, L, H] -> [B, K, H] -> [B, K*H]
        pooled_heads = torch.bmm(weights.transpose(1, 2), h).reshape(h.shape[0], -1)
        return self.head_merge(pooled_heads)

    def pool_hidden(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_ema_target: bool = False,
    ) -> torch.Tensor:
        """Multi-head salience pooling over FoldMind 2-Simplicial hidden states -> [B, latent_dim]."""
        pooled = self._salience_pool_vec(hidden_states, attention_mask)
        if use_ema_target:
            with torch.no_grad():
                return self.target_proj(pooled.detach())
        return self.encoder_proj(pooled)

    def predict_action_direct(
        self,
        z_t: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
        prev_action_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Search-free Direct Mode inference:
        Uses explicit goal anchor `z_goal` if provided, else inferred latent intent `goal_query_net(z_t)`.
        """
        zg = z_goal if z_goal is not None else self.goal_query_net(z_t)
        return self.action_law.forward_four_slots(z_t, zg, prev_action_id=prev_action_id, detach_endpoint=True)

    def compute_intact_loss(
        self,
        z_clean: torch.Tensor,
        z_noisy: torch.Tensor,
        z_next: torch.Tensor,
        z_goal: torch.Tensor,
        action_labels: torch.Tensor,
        prev_action_id: Optional[torch.Tensor] = None,
        w_inv: float = 2.5,
        w_fwd: float = 1.0,
        w_act: float = 1.5,
        w_vic: float = 2.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Full INTACT-JEPA objective:
          1. Latent Surface-Noise Invariance: MSE(norm(z_noisy), sg(norm(z_clean)))
          2. Forward JEPA Transition:         MSE(norm(Pred(z_clean, a_t)), sg(norm(z_next)))
          3. Isomorphic 4-Slot Action Law with Asymmetric Endpoint Gradients:
               - Local path: CE(ActionLaw(z_clean, z_next, detach=False), a_t)  [active grad on z_next!]
               - Goal path:  CE(ActionLaw(z_noisy, z_goal, detach=True),  a_t)  [stop-grad on z_goal!]
               - Direct goal-inference alignment: MSE(goal_query_net(z_noisy), sg(z_goal))
          4. VICReg anti-collapse on z_clean & z_noisy
        """
        # 1. Surface-noise invariance in normalized latent space
        inv_loss = F.mse_loss(F.normalize(z_noisy, dim=-1), F.normalize(z_clean.detach(), dim=-1))

        # 2. Forward JEPA latent transition prediction
        a_emb = self.action_embed(action_labels)
        z_next_pred = self.forward_predictor(torch.cat([z_clean, a_emb], dim=-1))
        fwd_loss = F.mse_loss(F.normalize(z_next_pred, dim=-1), F.normalize(z_next.detach(), dim=-1))

        # 3. Isomorphic 4-slot action law with ASYMMETRIC endpoint gradients
        #    Local physical successor z_next: detach_endpoint=False (active grad)
        logits_local = self.action_law.forward_four_slots(
            z_clean, z_next, prev_action_id=prev_action_id, detach_endpoint=False
        )
        #    Future goal anchor z_goal: detach_endpoint=True (stop-gradient anchor!)
        logits_goal = self.action_law.forward_four_slots(
            z_noisy, z_goal, prev_action_id=prev_action_id, detach_endpoint=True
        )
        #    Direct search-free goal head alignment so test-time needs zero search
        z_goal_inferred = self.goal_query_net(z_noisy)
        goal_align_loss = F.mse_loss(F.normalize(z_goal_inferred, dim=-1), F.normalize(z_goal.detach(), dim=-1))
        logits_direct = self.action_law.forward_four_slots(
            z_noisy, z_goal_inferred, prev_action_id=prev_action_id, detach_endpoint=False
        )

        act_loss = (
            F.cross_entropy(logits_local, action_labels)
            + F.cross_entropy(logits_goal, action_labels)
            + F.cross_entropy(logits_direct, action_labels)
            + 0.5 * goal_align_loss
        )

        # 4. VICReg collapse prevention
        v1, c1 = vicreg_loss(z_clean)
        v2, c2 = vicreg_loss(z_noisy)
        vic_loss = (v1 + v2) * 0.5 + 0.1 * (c1 + c2) * 0.5

        total = w_inv * inv_loss + w_fwd * fwd_loss + w_act * act_loss + w_vic * vic_loss
        metrics = {
            "intact_total": float(total.item()),
            "inv_loss": float(inv_loss.item()),
            "fwd_loss": float(fwd_loss.item()),
            "act_loss": float(act_loss.item()),
            "vic_loss": float(vic_loss.item()),
        }
        return total, metrics
