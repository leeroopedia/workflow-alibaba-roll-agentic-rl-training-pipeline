"""Tests for advantage estimation and policy loss computation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.training.advantage import compute_advantage, compute_gae, compute_reinforce_return
from src.training.policy_loss import compute_ppo_loss


def test_reinforce_return() -> None:
    """REINFORCE returns are correctly computed."""
    rewards = torch.tensor([[0.0, 0.0, 1.0]])
    advantages, returns = compute_reinforce_return(rewards, gamma=1.0)
    assert torch.allclose(returns, torch.tensor([[1.0, 1.0, 1.0]]))


def test_gae_with_zero_values() -> None:
    """GAE with zero values reduces to discounted returns."""
    rewards = torch.tensor([[0.0, 0.0, 1.0]])
    values = torch.zeros(1, 3)
    advantages, returns = compute_gae(rewards, values, gamma=1.0, lambd=1.0)
    expected = torch.tensor([[1.0, 1.0, 1.0]])
    assert torch.allclose(advantages, expected)


def test_compute_advantage_grpo() -> None:
    """compute_advantage dispatches correctly for GRPO."""
    rewards = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.5]])
    mask = torch.ones(2, 3)
    advantages, returns, metrics = compute_advantage(
        rewards, mask, adv_estimator="grpo", gamma=1.0
    )
    assert advantages.shape == (2, 3)
    assert returns.shape == (2, 3)


def test_compute_advantage_with_clip() -> None:
    """Advantage clipping limits extreme values."""
    rewards = torch.tensor([[10.0, 0.0, 0.0]])
    mask = torch.ones(1, 3)
    advantages, _, metrics = compute_advantage(
        rewards, mask, adv_estimator="reinforce", advantage_clip=1.0
    )
    assert advantages.max().item() <= 1.0
    assert advantages.min().item() >= -1.0


def test_ppo_loss_basic() -> None:
    """PPO loss computation returns valid loss and metrics."""
    batch_size, seq_len = 2, 4
    log_probs = torch.randn(batch_size, seq_len)
    old_log_probs = log_probs.clone()
    advantages = torch.randn(batch_size, seq_len)
    mask = torch.ones(batch_size, seq_len)

    loss, metrics = compute_ppo_loss(log_probs, old_log_probs, advantages, mask)
    assert loss.shape == ()
    assert "actor/pg_loss" in metrics
    assert "actor/clipfrac" in metrics
    assert "actor/total_loss" in metrics


def test_ppo_loss_zero_clip_with_same_probs() -> None:
    """When log probs match, ratio=1 and clip fraction should be 0."""
    log_probs = torch.zeros(2, 4)
    old_log_probs = torch.zeros(2, 4)
    advantages = torch.ones(2, 4)
    mask = torch.ones(2, 4)

    _, metrics = compute_ppo_loss(log_probs, old_log_probs, advantages, mask)
    assert metrics["actor/ratio_mean"] == 1.0
    assert metrics["actor/clipfrac"] == 0.0


if __name__ == "__main__":
    test_reinforce_return()
    test_gae_with_zero_values()
    test_compute_advantage_grpo()
    test_compute_advantage_with_clip()
    test_ppo_loss_basic()
    test_ppo_loss_zero_clip_with_same_probs()
    print("All training tests passed!")
