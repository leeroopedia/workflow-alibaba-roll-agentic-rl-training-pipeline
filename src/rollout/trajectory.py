"""
Data structures for multi-turn agent trajectories.

A Trajectory collects the full sequence of observations, actions, and rewards
from one episode of environment interaction.

Reference: roll/distributed/scheduler/protocol.py (DataProto fields)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TrajectoryStep:
    """A single turn of agent-environment interaction.

    Attributes:
        step_idx: Zero-based step index within the trajectory.
        observation: Text observation the agent received.
        action: The agent's response (raw text before parsing).
        parsed_action: The extracted action string.
        reward: Scalar reward for this step.
        done: Whether the episode terminated after this step.
        info: Additional metadata from the environment.
    """

    step_idx: int
    observation: str
    action: str
    parsed_action: str
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """Complete multi-turn trajectory from one episode.

    Attributes:
        traj_id: Unique trajectory identifier.
        group_id: Group identifier (trajectories in the same group share seeds).
        env_tag: Environment type tag (e.g. "SimpleSokoban", "FrozenLake").
        steps: Ordered list of interaction steps.
        episode_reward: Final episode-level reward.
        seed: Random seed used for this episode.
    """

    traj_id: str
    group_id: int
    env_tag: str
    steps: List[TrajectoryStep] = field(default_factory=list)
    episode_reward: float = 0.0
    seed: Optional[int] = None

    @property
    def num_steps(self) -> int:
        """Number of interaction steps in this trajectory."""
        return len(self.steps)

    @property
    def total_step_reward(self) -> float:
        """Sum of all per-step rewards."""
        return sum(s.reward for s in self.steps)

    @property
    def is_success(self) -> bool:
        """Whether the episode ended with a positive episode reward."""
        return self.episode_reward > 0.0

    def add_step(self, step: TrajectoryStep) -> None:
        """Append a step to the trajectory."""
        self.steps.append(step)

    def get_observations(self) -> List[str]:
        """Return the sequence of observations."""
        return [s.observation for s in self.steps]

    def get_actions(self) -> List[str]:
        """Return the sequence of parsed actions."""
        return [s.parsed_action for s in self.steps]

    def get_step_rewards(self) -> List[float]:
        """Return the sequence of per-step rewards."""
        return [s.reward for s in self.steps]
