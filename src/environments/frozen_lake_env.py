"""
FrozenLake environment for agentic RL training.

The agent navigates a grid to reach a goal while avoiding holes. The ice
may be slippery, causing the agent to slide in unintended directions.

Reference: roll/agentic/env/frozen_lake.py
"""

import logging
import random
from typing import Dict, List, Optional, Tuple

from src.environments.base_env import BaseEnvironment, StepResult

logger = logging.getLogger(__name__)

# Cell types
START = "S"
FROZEN = "F"
HOLE = "H"
GOAL = "G"

DIRECTIONS: Dict[str, Tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}

DEFAULT_MAP_4X4: List[str] = [
    "SFFF",
    "FHFH",
    "FFFH",
    "HFFG",
]


class FrozenLakeEnv(BaseEnvironment):
    """Grid-based FrozenLake navigation environment.

    Args:
        grid_map: List of strings defining the grid layout.
        is_slippery: If True, the agent may slide perpendicular to the intended direction.
        max_steps: Maximum actions before the episode terminates.
        format_penalty: Reward penalty for an unparseable action.
    """

    def __init__(
        self,
        grid_map: Optional[List[str]] = None,
        is_slippery: bool = False,
        max_steps: int = 10,
        format_penalty: float = -0.01,
    ) -> None:
        self.grid_map = grid_map or DEFAULT_MAP_4X4
        self.rows = len(self.grid_map)
        self.cols = len(self.grid_map[0])
        self.is_slippery = is_slippery
        self.max_steps = max_steps
        self.format_penalty = format_penalty

        self.player_pos: Tuple[int, int] = (0, 0)
        self.step_count: int = 0
        self.fell_in_hole: bool = False
        self.reached_goal: bool = False
        self._rng = random.Random()

    def reset(self, seed: Optional[int] = None) -> str:
        """Reset environment to the start position."""
        self._rng = random.Random(seed)
        self.step_count = 0
        self.fell_in_hole = False
        self.reached_goal = False

        # Find start position
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid_map[r][c] == START:
                    self.player_pos = (r, c)
                    break

        return self._render()

    def step(self, action: str) -> StepResult:
        """Execute one action. Slippery ice may alter the actual direction."""
        self.step_count += 1
        action_lower = action.strip().lower()

        if action_lower not in DIRECTIONS:
            return StepResult(
                observation=self._render(),
                reward=self.format_penalty,
                done=self.step_count >= self.max_steps,
                info={"invalid_action": True},
            )

        # Resolve actual direction (slippery ice)
        if self.is_slippery:
            perpendicular = _get_perpendicular(action_lower)
            actual = self._rng.choice([action_lower] + perpendicular)
        else:
            actual = action_lower

        dr, dc = DIRECTIONS[actual]
        pr, pc = self.player_pos
        nr, nc = pr + dr, pc + dc

        # Clamp to grid bounds
        nr = max(0, min(nr, self.rows - 1))
        nc = max(0, min(nc, self.cols - 1))

        self.player_pos = (nr, nc)
        cell = self.grid_map[nr][nc]

        reward = 0.0
        if cell == HOLE:
            self.fell_in_hole = True
            reward = 0.0
        elif cell == GOAL:
            self.reached_goal = True
            reward = 1.0

        done = self.fell_in_hole or self.reached_goal or self.step_count >= self.max_steps

        return StepResult(
            observation=self._render(),
            reward=reward,
            done=done,
            info={
                "fell_in_hole": self.fell_in_hole,
                "reached_goal": self.reached_goal,
                "actual_direction": actual,
            },
        )

    def get_reward(self) -> float:
        """Return 1.0 if the goal was reached, 0.0 otherwise."""
        return 1.0 if self.reached_goal else 0.0

    def _render(self) -> str:
        """Render the grid showing the player's current position."""
        lines = []
        for r in range(self.rows):
            row_chars = []
            for c in range(self.cols):
                if (r, c) == self.player_pos:
                    row_chars.append("P")
                else:
                    row_chars.append(self.grid_map[r][c])
            lines.append(" ".join(row_chars))
        return "\n".join(lines)


def _get_perpendicular(direction: str) -> List[str]:
    """Return perpendicular directions for slippery ice mechanics."""
    if direction in ("up", "down"):
        return ["left", "right"]
    return ["up", "down"]
