"""
Reward computation, return estimation, and normalization for agentic RL.

Handles trajectory-level and step-level reward processing, including
discounted returns for GiGPO and group-based reward normalization.

Reference: roll/pipeline/agentic/utils.py
    - compute_discounted_returns (L59-94)
    - compute_response_level_rewards (L178-233)
    - agentic_reward_norm (L98-152)
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch

from src.rollout.trajectory import Trajectory

logger = logging.getLogger(__name__)


def compute_discounted_returns(
    step_rewards: torch.Tensor,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Compute discounted returns from per-step rewards (backward cumulation).

    For a sequence of rewards [r_0, r_1, ..., r_T], computes:
        G_t = r_t + gamma * G_{t+1}   (with G_{T+1} = 0)

    Used in GiGPO and step_reinforce advantage estimators to assign
    multi-step credit across trajectory turns.

    Args:
        step_rewards: Tensor of shape (num_steps,) with per-step rewards.
        gamma: Discount factor. 1.0 means no discounting.

    Returns:
        Tensor of shape (num_steps,) with discounted returns.

    Example:
        >>> rewards = torch.tensor([0.0, 0.0, 1.0])
        >>> compute_discounted_returns(rewards, gamma=0.95)
        tensor([0.9025, 0.9500, 1.0000])
    """
    num_steps = step_rewards.shape[0]
    returns = torch.zeros_like(step_rewards)
    running_return = 0.0

    for t in reversed(range(num_steps)):
        running_return = step_rewards[t].item() + gamma * running_return
        returns[t] = running_return

    return returns


def normalize_rewards(
    rewards: torch.Tensor,
    norm_mean: bool = True,
    norm_std: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalize rewards by subtracting mean and/or dividing by std.

    Args:
        rewards: Tensor of reward values to normalize.
        norm_mean: Whether to subtract the mean.
        norm_std: Whether to divide by the standard deviation.
        eps: Small constant for numerical stability.

    Returns:
        Normalized reward tensor.
    """
    result = rewards.float()

    if norm_mean:
        result = result - result.mean()

    if norm_std and result.numel() > 1:
        std = result.std()
        if std.abs() > eps:
            result = result / (std + eps)
        else:
            result = torch.zeros_like(result)

    return result


def compute_response_level_rewards(
    trajectories: List[Trajectory],
    adv_estimator: str = "grpo",
    episode_reward_weight: float = 1.0,
    step_reward_weight: float = 1.0,
    step_reward_gamma: float = 0.95,
    reward_clip: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute per-trajectory response-level rewards from collected trajectories.

    Implements different reward computation strategies depending on the advantage
    estimator:
    - **grpo/reinforce**: Uses episode_reward as the response-level reward.
    - **gigpo**: Combines normalized episode rewards with normalized discounted
      step returns, weighted by episode_reward_weight and step_reward_weight.
    - **step_reinforce**: Uses discounted step returns as response-level rewards.

    Args:
        trajectories: List of completed Trajectory objects.
        adv_estimator: Advantage estimator type.
        episode_reward_weight: Weight for episode-level reward (GiGPO).
        step_reward_weight: Weight for step-level reward (GiGPO).
        step_reward_gamma: Discount factor for step returns.
        reward_clip: Clip rewards to [-clip, +clip]. None to disable.

    Returns:
        Tuple of:
        - rewards: Tensor of shape (num_trajectories,) with response-level rewards.
        - metrics: Dict of summary metrics about the rewards.
    """
    metrics: Dict[str, float] = {}

    if adv_estimator == "gigpo":
        # GiGPO: combine episode + step rewards
        episode_rewards = torch.tensor(
            [t.episode_reward for t in trajectories], dtype=torch.float32
        )
        episode_rewards_norm = normalize_rewards(episode_rewards, norm_mean=True, norm_std=True)

        step_returns = []
        for traj in trajectories:
            step_r = torch.tensor(traj.get_step_rewards(), dtype=torch.float32)
            discounted = compute_discounted_returns(step_r, gamma=step_reward_gamma)
            # Use the first step's return as the trajectory-level step reward
            step_returns.append(discounted[0].item() if len(discounted) > 0 else 0.0)

        step_rewards_tensor = torch.tensor(step_returns, dtype=torch.float32)
        step_rewards_norm = normalize_rewards(step_rewards_tensor, norm_mean=True, norm_std=True)

        rewards = (
            episode_reward_weight * episode_rewards_norm
            + step_reward_weight * step_rewards_norm
        )

        metrics["episode_rewards_norm/mean"] = episode_rewards_norm.mean().item()
        metrics["step_rewards_norm/mean"] = step_rewards_norm.mean().item()

    elif adv_estimator == "step_reinforce":
        step_returns = []
        for traj in trajectories:
            step_r = torch.tensor(traj.get_step_rewards(), dtype=torch.float32)
            discounted = compute_discounted_returns(step_r, gamma=step_reward_gamma)
            step_returns.append(discounted[0].item() if len(discounted) > 0 else 0.0)

        rewards = torch.tensor(step_returns, dtype=torch.float32)
        rewards = normalize_rewards(rewards, norm_mean=True, norm_std=True)

    else:
        # grpo, reinforce, gae, agentic_reinforce: use episode reward
        rewards = torch.tensor(
            [t.episode_reward for t in trajectories], dtype=torch.float32
        )
        rewards = normalize_rewards(rewards, norm_mean=True, norm_std=True)

    # Clip rewards if configured
    if reward_clip is not None and reward_clip > 0:
        clip_frac = (rewards.abs() > reward_clip).float().mean().item()
        metrics["reward_clip_frac"] = clip_frac
        rewards = rewards.clamp(-reward_clip, reward_clip)

    metrics["rewards/mean"] = rewards.mean().item()
    metrics["rewards/std"] = rewards.std().item() if rewards.numel() > 1 else 0.0
    metrics["rewards/max"] = rewards.max().item()
    metrics["rewards/min"] = rewards.min().item()

    return rewards, metrics
