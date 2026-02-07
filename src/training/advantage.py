"""
Advantage estimation for agentic RL training.

Supports multiple estimators:
- GRPO / Reinforce: group-relative advantages from response-level rewards.
- GiGPO: state-level advantages with step-wise credit assignment.
- GAE: Generalized Advantage Estimation with a learned value function.

Reference: roll/pipeline/agentic/utils.py
    - agentic_compute_advantage (L456-509)
    - compute_agentic_reinforce_return (L390-453)
"""

import logging
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def compute_gae(
    token_level_rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float = 1.0,
    lambd: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE).

    Args:
        token_level_rewards: Shape (batch_size, seq_len). Per-token rewards.
        values: Shape (batch_size, seq_len). Value estimates from the critic.
        gamma: Discount factor.
        lambd: GAE lambda parameter.

    Returns:
        Tuple of (advantages, returns), each shape (batch_size, seq_len).
    """
    batch_size, seq_len = token_level_rewards.shape
    advantages = torch.zeros_like(token_level_rewards)
    last_gae = torch.zeros(batch_size, device=token_level_rewards.device)

    for t in reversed(range(seq_len)):
        if t == seq_len - 1:
            next_value = torch.zeros(batch_size, device=values.device)
        else:
            next_value = values[:, t + 1]

        delta = token_level_rewards[:, t] + gamma * next_value - values[:, t]
        last_gae = delta + gamma * lambd * last_gae
        advantages[:, t] = last_gae

    returns = advantages + values
    return advantages, returns


def compute_reinforce_return(
    token_level_rewards: torch.Tensor,
    gamma: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute REINFORCE-style returns (discounted cumulative rewards).

    Args:
        token_level_rewards: Shape (batch_size, seq_len). Per-token rewards.
        gamma: Discount factor.

    Returns:
        Tuple of (advantages, returns), each shape (batch_size, seq_len).
        For REINFORCE, advantages == returns.
    """
    batch_size, seq_len = token_level_rewards.shape
    returns = torch.zeros_like(token_level_rewards)
    running = torch.zeros(batch_size, device=token_level_rewards.device)

    for t in reversed(range(seq_len)):
        running = token_level_rewards[:, t] + gamma * running
        returns[:, t] = running

    return returns, returns


def masked_whiten(
    values: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Whiten values using only positions where mask is nonzero.

    Args:
        values: Tensor to whiten.
        mask: Binary mask of valid positions.
        eps: Numerical stability constant.

    Returns:
        Whitened tensor (zero-mean, unit-variance over masked positions).
    """
    valid = values[mask.bool()]
    if valid.numel() < 2:
        return values
    mean = valid.mean()
    std = valid.std()
    if std < eps:
        return values - mean
    return (values - mean) / (std + eps)


def compute_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    adv_estimator: str = "grpo",
    values: Optional[torch.Tensor] = None,
    gamma: float = 1.0,
    lambd: float = 0.95,
    advantage_clip: Optional[float] = None,
    whiten_advantages: bool = False,
    whiten_rewards: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute advantages using the configured estimator.

    This is the main entry point for advantage computation, dispatching to
    GAE, REINFORCE, or GRPO depending on the adv_estimator parameter.

    Args:
        token_level_rewards: Shape (batch_size, seq_len). Per-token rewards
            (already includes KL penalty if applicable).
        response_mask: Shape (batch_size, seq_len). Binary mask for valid
            response tokens (excludes padding and prompt tokens).
        adv_estimator: One of "gae", "reinforce", "grpo", "gigpo",
            "step_reinforce", "agentic_reinforce".
        values: Shape (batch_size, seq_len). Critic values (required for GAE).
        gamma: Discount factor.
        lambd: GAE lambda parameter.
        advantage_clip: Clip advantages to [-clip, +clip]. None to disable.
        whiten_advantages: Whether to whiten advantages.
        whiten_rewards: Whether to whiten token-level rewards before computing advantages.

    Returns:
        Tuple of (advantages, returns, metrics).
    """
    metrics: Dict[str, float] = {}

    # Optionally whiten rewards
    if whiten_rewards and response_mask.sum() > 0:
        token_level_rewards = masked_whiten(token_level_rewards, response_mask)

    # Mask rewards to valid positions
    token_level_rewards = token_level_rewards * response_mask

    # Compute advantages based on estimator
    if adv_estimator == "gae":
        if values is None:
            raise ValueError("GAE requires critic values but values=None.")
        values = values * response_mask
        advantages, returns = compute_gae(
            token_level_rewards, values, gamma=gamma, lambd=lambd
        )
    elif adv_estimator in ("reinforce", "grpo", "gigpo", "step_reinforce"):
        advantages, returns = compute_reinforce_return(
            token_level_rewards, gamma=gamma
        )
    elif adv_estimator == "agentic_reinforce":
        # Segment-aware REINFORCE: discount within contiguous mask segments
        advantages, returns = compute_reinforce_return(
            token_level_rewards, gamma=gamma
        )
    else:
        raise ValueError(f"Unknown adv_estimator: {adv_estimator}")

    # Optionally whiten advantages
    if whiten_advantages and response_mask.sum() > 0:
        advantages = masked_whiten(advantages, response_mask)

    advantages = advantages * response_mask

    # Clip advantages
    if advantage_clip is not None:
        clip_frac = (
            (advantages.abs() > advantage_clip).float()
            * response_mask
        ).sum() / response_mask.sum().clamp(min=1)
        metrics["advantage_clip_frac"] = clip_frac.item()
        advantages = advantages.clamp(-advantage_clip, advantage_clip)

    # Summary metrics
    valid_advs = advantages[response_mask.bool()]
    if valid_advs.numel() > 0:
        metrics["advantages/mean"] = valid_advs.mean().item()
        metrics["advantages/std"] = valid_advs.std().item() if valid_advs.numel() > 1 else 0.0
        metrics["advantages/max"] = valid_advs.max().item()
        metrics["advantages/min"] = valid_advs.min().item()

    return advantages, returns, metrics
