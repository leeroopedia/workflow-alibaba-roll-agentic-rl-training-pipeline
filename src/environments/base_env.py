"""
Abstract base class for environments used in agentic RL training.

Every environment must implement reset(), step(), and get_reward() so that the
rollout scheduler can drive multi-turn agent-environment interaction loops.

Reference: roll/agentic/env/ (Sokoban, FrozenLake interfaces)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class StepResult:
    """Result returned by an environment after one agent action.

    Attributes:
        observation: Text observation the agent sees next.
        reward: Scalar reward for this step.
        done: Whether the episode has terminated.
        info: Optional metadata about the step.
    """

    observation: str
    reward: float
    done: bool
    info: Dict[str, Any]


class BaseEnvironment(ABC):
    """Abstract environment interface for agentic training.

    Subclasses must implement ``reset``, ``step``, and ``get_reward`` to
    provide a task that an LLM agent can interact with over multiple turns.
    """

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> str:
        """Reset the environment and return the initial observation.

        Args:
            seed: Optional random seed for reproducibility within a group.

        Returns:
            The initial text observation for the agent.
        """

    @abstractmethod
    def step(self, action: str) -> StepResult:
        """Apply the agent's action and advance the environment.

        Args:
            action: The parsed action string from the agent's response.

        Returns:
            StepResult: observation, reward, done flag, and info dict.
        """

    @abstractmethod
    def get_reward(self) -> float:
        """Return the final episode reward after the episode ends.

        Returns:
            Scalar episode-level reward.
        """
