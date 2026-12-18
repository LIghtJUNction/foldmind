"""
NanoMind Post-Training & Alignment Losses:
1. SimPO (Simple Preference Optimization, Meng et al. 2024): reference-free, length-normalized
   preference optimization with target reward margin gamma.
2. Length-normalized DPO + NLL regularization (CPO/DPO-NLL).
3. Dr. GRPO / DAPO policy loss: unbiased advantage (no std division), constant token normalization,
   and asymmetric Clip-Higher [1 - eps_low, 1 + eps_high] to prevent entropy collapse.
"""
import torch
import torch.nn.functional as F


def simpo_loss(
    policy_log_probs: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
    nll_weight: float = 0.0,
):
    """
    Reference-free SimPO loss.
    policy_log_probs, mask: shape (2 * B, seq_len), first half chosen, second half rejected.
    Returns: (loss, metrics_dict)
    """
    lengths = mask.sum(dim=1).clamp(min=1.0)
    avg_log_probs = (policy_log_probs * mask).sum(dim=1) / lengths

    half = avg_log_probs.shape[0] // 2
    chosen_avg = avg_log_probs[:half]
    rejected_avg = avg_log_probs[half:]

    logits = beta * (chosen_avg - rejected_avg) - gamma
    pref_loss = -F.logsigmoid(logits).mean()

    if nll_weight > 0.0:
        nll_loss = -chosen_avg.mean()
        total_loss = pref_loss + nll_weight * nll_loss
    else:
        nll_loss = pref_loss.new_zeros(())
        total_loss = pref_loss

    with torch.no_grad():
        reward_margin = (chosen_avg - rejected_avg).mean().item()
        reward_acc = (chosen_avg > rejected_avg).float().mean().item()

    return total_loss, {
        "pref_loss": pref_loss.item(),
        "nll_loss": nll_loss.item(),
        "reward_margin": reward_margin,
        "reward_acc": reward_acc,
    }


def dpo_loss_v2(
    ref_log_probs: torch.Tensor,
    policy_log_probs: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 0.1,
    length_norm: bool = False,
    nll_weight: float = 0.0,
):
    """
    Standard or length-normalized DPO with optional NLL regularization on chosen responses.
    """
    lengths = mask.sum(dim=1).clamp(min=1.0)
    if length_norm:
        ref_seq = (ref_log_probs * mask).sum(dim=1) / lengths
        pol_seq = (policy_log_probs * mask).sum(dim=1) / lengths
    else:
        ref_seq = (ref_log_probs * mask).sum(dim=1)
        pol_seq = (policy_log_probs * mask).sum(dim=1)

    half = ref_seq.shape[0] // 2
    chosen_ref, reject_ref = ref_seq[:half], ref_seq[half:]
    chosen_pol, reject_pol = pol_seq[:half], pol_seq[half:]

    logits = (chosen_pol - reject_pol) - (chosen_ref - reject_ref)
    pref_loss = -F.logsigmoid(beta * logits).mean()

    if nll_weight > 0.0:
        chosen_avg = ((policy_log_probs[:half] * mask[:half]).sum(dim=1) / lengths[:half]).mean()
        nll_loss = -chosen_avg
        total_loss = pref_loss + nll_weight * nll_loss
    else:
        nll_loss = pref_loss.new_zeros(())
        total_loss = pref_loss

    with torch.no_grad():
        reward_margin = logits.mean().item()
        reward_acc = (logits > 0).float().mean().item()

    return total_loss, {
        "pref_loss": pref_loss.item(),
        "nll_loss": nll_loss.item(),
        "reward_margin": reward_margin,
        "reward_acc": reward_acc,
    }


def compute_dr_grpo_dapo_loss(
    per_token_logps: torch.Tensor,
    old_per_token_logps: torch.Tensor,
    rewards: torch.Tensor,
    completion_mask: torch.Tensor,
    num_generations: int,
    ref_per_token_logps: torch.Tensor = None,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    beta: float = 0.0,
    unbiased_adv: bool = True,
    max_completion_len: int = None,
):
    """
    Dr. GRPO + DAPO Clip-Higher loss.
    - unbiased_adv=True (Dr. GRPO): advantages = r - mean(r), removing std division difficulty bias.
    - Asymmetric clipping [1 - eps_low, 1 + eps_high] (DAPO): prevents entropy collapse.
    - Constant length normalization (Dr. GRPO): divides by max_completion_len instead of per-seq length,
      removing length bias on incorrect/correct responses.
    """
    grouped = rewards.view(-1, num_generations)
    mean_r = grouped.mean(dim=1).repeat_interleave(num_generations)
    if unbiased_adv:
        advantages = rewards - mean_r
    else:
        std_r = grouped.std(dim=1, unbiased=False).repeat_interleave(num_generations)
        advantages = (rewards - mean_r) / (std_r + 1e-4)

    ratio = torch.exp(per_token_logps - old_per_token_logps.detach())
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

    adv_unsq = advantages.unsqueeze(1)
    pg_loss1 = -adv_unsq * ratio
    pg_loss2 = -adv_unsq * clipped_ratio
    per_token_loss = torch.maximum(pg_loss1, pg_loss2)

    if beta > 0.0 and ref_per_token_logps is not None:
        kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1.0
        per_token_loss = per_token_loss + beta * kl
    else:
        kl = per_token_logps.new_zeros(per_token_logps.shape)

    mask_f = completion_mask.float()
    if max_completion_len is not None and max_completion_len > 0:
        loss = (per_token_loss * mask_f).sum(dim=1).mean() / float(max_completion_len)
    else:
        loss = (per_token_loss * mask_f).sum() / mask_f.sum().clamp(min=1.0)

    with torch.no_grad():
        clip_frac = (((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)).float() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        mean_kl = (kl * mask_f).sum() / mask_f.sum().clamp(min=1.0)

    return loss, {
        "pg_loss": loss.item(),
        "clip_frac": clip_frac.item(),
        "mean_kl": mean_kl.item(),
        "adv_abs_mean": advantages.abs().mean().item(),
    }
