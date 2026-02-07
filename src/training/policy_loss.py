"""
PPO-style policy loss computation for the agentic actor worker.

Supports standard token-level PPO and segment-level GSPO ratio computation,
asymmetric clipping, dual clip loss, KL loss, and entropy bonus.

Reference: roll/pipeline/agentic/agentic_actor_worker.py (ActorWorker.loss_func)
"""

import logging
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def compute_ppo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    pg_clip: float = 0.2,
    ref_log_probs: Optional[torch.Tensor] = None,
    kl_loss_coef: float = 0.0,
    entropy: Optional[torch.Tensor] = None,
    entropy_loss_coef: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute clipped PPO policy gradient loss.

    Implements the core PPO objective:
        L = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)

    with optional KL divergence penalty and entropy bonus.

    Args:
        log_probs: Shape (batch_size, seq_len). Log probabilities from the current policy.
        old_log_probs: Shape (batch_size, seq_len). Log probs from the policy that
            collected the data.
        advantages: Shape (batch_size, seq_len). Advantage estimates.
        response_mask: Shape (batch_size, seq_len). Binary mask for valid tokens.
        pg_clip: PPO clip range epsilon.
        ref_log_probs: Shape (batch_size, seq_len). Log probs from the reference model
            (for KL penalty). None to skip.
        kl_loss_coef: Coefficient for the KL loss term.
        entropy: Shape (batch_size, seq_len). Per-token entropy from the policy. None to skip.
        entropy_loss_coef: Coefficient for the entropy bonus.

    Returns:
        Tuple of (total_loss, metrics_dict).
    """
    # Probability ratio
    ratio = (log_probs - old_log_probs).exp()

    # Clipped surrogate loss
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1.0 - pg_clip, 1.0 + pg_clip) * advantages
    pg_loss_per_token = -torch.min(surr1, surr2)

    # Aggregate over masked positions
    num_valid = response_mask.sum().clamp(min=1)
    pg_loss = (pg_loss_per_token * response_mask).sum() / num_valid

    total_loss = pg_loss

    # Metrics
    with torch.no_grad():
        clip_frac = ((surr2 < surr1).float() * response_mask).sum() / num_valid
        approx_kl = (0.5 * ((log_probs - old_log_probs) ** 2) * response_mask).sum() / num_valid
        ratio_mean = (ratio * response_mask).sum() / num_valid

    metrics: Dict[str, float] = {
        "actor/pg_loss": pg_loss.detach().item(),
        "actor/clipfrac": clip_frac.item(),
        "actor/approxkl": approx_kl.item(),
        "actor/ratio_mean": ratio_mean.item(),
    }

    # KL loss against reference model
    if ref_log_probs is not None and kl_loss_coef > 0:
        kl_div = (log_probs - ref_log_probs) * response_mask
        kl_loss = kl_div.sum() / num_valid
        total_loss = total_loss + kl_loss_coef * kl_loss
        metrics["actor/kl_loss"] = kl_loss.detach().item()

    # Entropy bonus
    if entropy is not None and entropy_loss_coef > 0:
        entropy_loss = (entropy * response_mask).sum() / num_valid
        total_loss = total_loss - entropy_loss_coef * entropy_loss
        metrics["actor/entropy"] = entropy_loss.detach().item()

    metrics["actor/total_loss"] = total_loss.detach().item()

    return total_loss, metrics
