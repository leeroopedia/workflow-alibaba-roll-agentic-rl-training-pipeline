"""Tests for environment implementations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.sokoban_env import SokobanEnv
from src.environments.frozen_lake_env import FrozenLakeEnv


def test_sokoban_reset() -> None:
    """Sokoban reset returns a non-empty grid string."""
    env = SokobanEnv(dim_room=(6, 6), num_boxes=1, max_steps=5)
    obs = env.reset(seed=42)
    assert isinstance(obs, str)
    assert len(obs) > 0
    assert "P" in obs  # Player should be on the grid


def test_sokoban_step_valid_action() -> None:
    """Sokoban accepts valid directional actions."""
    env = SokobanEnv(dim_room=(6, 6), num_boxes=1, max_steps=5)
    env.reset(seed=42)
    result = env.step("up")
    assert isinstance(result.observation, str)
    assert isinstance(result.reward, float)
    assert isinstance(result.done, bool)


def test_sokoban_step_invalid_action() -> None:
    """Sokoban penalizes invalid actions."""
    env = SokobanEnv(dim_room=(6, 6), num_boxes=1, max_steps=5, format_penalty=-0.1)
    env.reset(seed=42)
    result = env.step("jump")
    assert result.reward == -0.1
    assert result.info.get("invalid_action") is True


def test_sokoban_episode_terminates() -> None:
    """Sokoban episode ends after max_steps."""
    env = SokobanEnv(dim_room=(6, 6), num_boxes=1, max_steps=3)
    env.reset(seed=42)
    for _ in range(3):
        result = env.step("right")
    assert result.done is True


def test_frozen_lake_reset() -> None:
    """FrozenLake reset returns a grid with the player."""
    env = FrozenLakeEnv(max_steps=5, is_slippery=False)
    obs = env.reset(seed=42)
    assert isinstance(obs, str)
    assert "P" in obs


def test_frozen_lake_valid_move() -> None:
    """FrozenLake processes valid directional actions."""
    env = FrozenLakeEnv(max_steps=5, is_slippery=False)
    env.reset(seed=42)
    result = env.step("right")
    assert isinstance(result.observation, str)
    assert isinstance(result.done, bool)


def test_frozen_lake_invalid_action() -> None:
    """FrozenLake penalizes invalid actions."""
    env = FrozenLakeEnv(max_steps=5, format_penalty=-0.5)
    env.reset(seed=42)
    result = env.step("fly")
    assert result.reward == -0.5


def test_frozen_lake_deterministic() -> None:
    """FrozenLake with same seed produces identical initial states."""
    env1 = FrozenLakeEnv(max_steps=5, is_slippery=False)
    env2 = FrozenLakeEnv(max_steps=5, is_slippery=False)
    obs1 = env1.reset(seed=123)
    obs2 = env2.reset(seed=123)
    assert obs1 == obs2


if __name__ == "__main__":
    test_sokoban_reset()
    test_sokoban_step_valid_action()
    test_sokoban_step_invalid_action()
    test_sokoban_episode_terminates()
    test_frozen_lake_reset()
    test_frozen_lake_valid_move()
    test_frozen_lake_invalid_action()
    test_frozen_lake_deterministic()
    print("All environment tests passed!")
