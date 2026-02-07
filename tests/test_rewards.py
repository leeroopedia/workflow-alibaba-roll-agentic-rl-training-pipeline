"""Tests for reward computation and normalization."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.rewards.reward_computation import (
    compute_discounted_returns,
    compute_response_level_rewards,
    normalize_rewards,
)
from src.rollout.trajectory import Trajectory, TrajectoryStep


def test_discounted_returns_no_discount() -> None:
    """With gamma=1.0, returns are cumulative sums from the end."""
    rewards = torch.tensor([1.0, 2.0, 3.0])
    returns = compute_discounted_returns(rewards, gamma=1.0)
    assert torch.allclose(returns, torch.tensor([6.0, 5.0, 3.0]))


def test_discounted_returns_with_discount() -> None:
    """With gamma<1, future rewards are discounted."""
    rewards = torch.tensor([0.0, 0.0, 1.0])
    returns = compute_discounted_returns(rewards, gamma=0.5)
    expected = torch.tensor([0.25, 0.5, 1.0])
    assert torch.allclose(returns, expected)


def test_normalize_rewards_mean_std() -> None:
    """Normalization produces zero-mean, unit-variance output."""
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    normed = normalize_rewards(rewards, norm_mean=True, norm_std=True)
    assert abs(normed.mean().item()) < 1e-5
    assert abs(normed.std().item() - 1.0) < 0.1


def test_normalize_rewards_mean_only() -> None:
    """Normalization with mean only shifts to zero mean."""
    rewards = torch.tensor([10.0, 20.0, 30.0])
    normed = normalize_rewards(rewards, norm_mean=True, norm_std=False)
    assert abs(normed.mean().item()) < 1e-5


def _make_trajectory(episode_reward: float, step_rewards: list) -> Trajectory:
    """Helper to create a trajectory with given rewards."""
    traj = Trajectory(traj_id="test", group_id=0, env_tag="test")
    for i, r in enumerate(step_rewards):
        traj.add_step(TrajectoryStep(
            step_idx=i,
            observation="obs",
            action="<answer>right</answer>",
            parsed_action="right",
            reward=r,
            done=(i == len(step_rewards) - 1),
        ))
    traj.episode_reward = episode_reward
    return traj


def test_response_level_rewards_grpo() -> None:
    """GRPO uses episode rewards, normalized."""
    trajs = [
        _make_trajectory(0.0, [0.0, 0.0]),
        _make_trajectory(1.0, [0.0, 1.0]),
        _make_trajectory(0.0, [0.0, 0.0]),
        _make_trajectory(1.0, [0.5, 0.5]),
    ]
    rewards, metrics = compute_response_level_rewards(trajs, adv_estimator="grpo")
    assert rewards.shape == (4,)
    assert "rewards/mean" in metrics


def test_response_level_rewards_gigpo() -> None:
    """GiGPO combines episode and step rewards."""
    trajs = [
        _make_trajectory(0.0, [0.0, 0.0]),
        _make_trajectory(1.0, [0.5, 0.5]),
    ]
    rewards, metrics = compute_response_level_rewards(
        trajs, adv_estimator="gigpo", step_reward_gamma=0.95
    )
    assert rewards.shape == (2,)


if __name__ == "__main__":
    test_discounted_returns_no_discount()
    test_discounted_returns_with_discount()
    test_normalize_rewards_mean_std()
    test_normalize_rewards_mean_only()
    test_response_level_rewards_grpo()
    test_response_level_rewards_gigpo()
    print("All reward tests passed!")
