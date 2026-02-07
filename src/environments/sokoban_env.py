"""
Sokoban environment for agentic RL training.

The agent must push boxes onto goal positions in a grid-based puzzle.
This is a simplified, self-contained implementation for demonstration.

Reference: roll/agentic/env/sokoban.py
"""

import logging
import random
from typing import Dict, List, Optional, Tuple

from src.environments.base_env import BaseEnvironment, StepResult

logger = logging.getLogger(__name__)

# Grid cell types
WALL = 0
FLOOR = 1
GOAL = 2
BOX_ON_GOAL = 3
BOX = 4
PLAYER = 5
PLAYER_ON_GOAL = 6

DEFAULT_GRID_VOCAB: Dict[int, str] = {
    WALL: "#",
    FLOOR: ".",
    GOAL: "G",
    BOX_ON_GOAL: "C",
    BOX: "B",
    PLAYER: "P",
    PLAYER_ON_GOAL: "@",
}

DIRECTIONS: Dict[str, Tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}


class SokobanEnv(BaseEnvironment):
    """Grid-based Sokoban puzzle environment.

    Args:
        dim_room: (rows, cols) dimensions of the room.
        num_boxes: Number of boxes and goals to place.
        max_steps: Maximum actions before the episode terminates.
        format_penalty: Reward penalty for an unparseable action.
        grid_vocab: Mapping from cell type int to display character.
    """

    def __init__(
        self,
        dim_room: Tuple[int, int] = (6, 6),
        num_boxes: int = 1,
        max_steps: int = 10,
        format_penalty: float = -0.05,
        grid_vocab: Optional[Dict[int, str]] = None,
    ) -> None:
        self.rows, self.cols = dim_room
        self.num_boxes = num_boxes
        self.max_steps = max_steps
        self.format_penalty = format_penalty
        self.grid_vocab = grid_vocab or DEFAULT_GRID_VOCAB

        self.grid: List[List[int]] = []
        self.player_pos: Tuple[int, int] = (0, 0)
        self.step_count: int = 0
        self.solved: bool = False

    def reset(self, seed: Optional[int] = None) -> str:
        """Generate a random Sokoban level and return the grid as text."""
        rng = random.Random(seed)
        self.step_count = 0
        self.solved = False

        # Initialize grid with walls on borders and floor inside
        self.grid = [[WALL] * self.cols for _ in range(self.rows)]
        for r in range(1, self.rows - 1):
            for c in range(1, self.cols - 1):
                self.grid[r][c] = FLOOR

        interior: List[Tuple[int, int]] = [
            (r, c) for r in range(1, self.rows - 1) for c in range(1, self.cols - 1)
        ]
        rng.shuffle(interior)

        positions = interior[: 1 + 2 * self.num_boxes]
        self.player_pos = positions[0]
        self.grid[self.player_pos[0]][self.player_pos[1]] = PLAYER

        for i in range(self.num_boxes):
            br, bc = positions[1 + i]
            self.grid[br][bc] = BOX

        for i in range(self.num_boxes):
            gr, gc = positions[1 + self.num_boxes + i]
            if self.grid[gr][gc] == FLOOR:
                self.grid[gr][gc] = GOAL

        return self._render()

    def step(self, action: str) -> StepResult:
        """Process one action and return the resulting state."""
        self.step_count += 1
        action_lower = action.strip().lower()

        if action_lower not in DIRECTIONS:
            return StepResult(
                observation=self._render(),
                reward=self.format_penalty,
                done=self.step_count >= self.max_steps,
                info={"invalid_action": True},
            )

        dr, dc = DIRECTIONS[action_lower]
        pr, pc = self.player_pos
        nr, nc = pr + dr, pc + dc

        reward = -0.01  # small step penalty
        moved = False

        if 0 <= nr < self.rows and 0 <= nc < self.cols and self.grid[nr][nc] != WALL:
            target_cell = self.grid[nr][nc]

            if target_cell in (FLOOR, GOAL):
                self._move_player(pr, pc, nr, nc)
                moved = True
            elif target_cell in (BOX, BOX_ON_GOAL):
                # Try to push box
                bnr, bnc = nr + dr, nc + dc
                if (
                    0 <= bnr < self.rows
                    and 0 <= bnc < self.cols
                    and self.grid[bnr][bnc] in (FLOOR, GOAL)
                ):
                    # Move box
                    if self.grid[bnr][bnc] == GOAL:
                        self.grid[bnr][bnc] = BOX_ON_GOAL
                    else:
                        self.grid[bnr][bnc] = BOX

                    # Restore cell under box
                    if target_cell == BOX_ON_GOAL:
                        self.grid[nr][nc] = GOAL
                    else:
                        self.grid[nr][nc] = FLOOR

                    self._move_player(pr, pc, nr, nc)
                    moved = True
                    reward = 0.1  # reward for successful push

        self.solved = self._check_solved()
        done = self.solved or self.step_count >= self.max_steps

        if self.solved:
            reward = 1.0

        return StepResult(
            observation=self._render(),
            reward=reward,
            done=done,
            info={"solved": self.solved, "moved": moved},
        )

    def get_reward(self) -> float:
        """Return 1.0 if solved, 0.0 otherwise."""
        return 1.0 if self.solved else 0.0

    def _move_player(self, old_r: int, old_c: int, new_r: int, new_c: int) -> None:
        """Move the player from old position to new position on the grid."""
        # Restore old cell
        if self.grid[old_r][old_c] == PLAYER_ON_GOAL:
            self.grid[old_r][old_c] = GOAL
        else:
            self.grid[old_r][old_c] = FLOOR

        # Place player on new cell
        if self.grid[new_r][new_c] == GOAL:
            self.grid[new_r][new_c] = PLAYER_ON_GOAL
        else:
            self.grid[new_r][new_c] = PLAYER

        self.player_pos = (new_r, new_c)

    def _check_solved(self) -> bool:
        """Check if all goals have boxes on them."""
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r][c] == GOAL or self.grid[r][c] == PLAYER_ON_GOAL:
                    return False
        return True

    def _render(self) -> str:
        """Render the grid as a text string."""
        lines = []
        for row in self.grid:
            lines.append(" ".join(self.grid_vocab.get(cell, "?") for cell in row))
        return "\n".join(lines)
