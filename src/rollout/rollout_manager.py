"""
Rollout manager for collecting agent-environment interaction trajectories.

Drives the multi-turn loop: presents observations to the agent (LLM), parses
actions from responses, steps the environment, and collects complete trajectories
grouped for variance reduction.

Reference: roll/distributed/scheduler/rollout_scheduler.py (RolloutScheduler)
           roll/pipeline/agentic/env_manager/traj_env_manager.py (TrajEnvManager)
"""

import logging
import re
import uuid
from typing import Callable, Dict, List, Optional, Tuple

from src.config.pipeline_config import AgenticPipelineConfig, EnvironmentConfig, EnvironmentManagerConfig
from src.environments.base_env import BaseEnvironment
from src.environments.frozen_lake_env import FrozenLakeEnv
from src.environments.sokoban_env import SokobanEnv
from src.rollout.trajectory import Trajectory, TrajectoryStep

logger = logging.getLogger(__name__)

# Registry mapping env_type strings to environment classes
ENV_REGISTRY: Dict[str, type] = {
    "sokoban": SokobanEnv,
    "frozen_lake": FrozenLakeEnv,
}

# Default action parsing pattern: extracts content inside <answer>...</answer>
ACTION_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Prompt template for formatting observations
AGENT_SYSTEM_TEMPLATE = (
    "You're a helpful assistant. You are a good game player. "
    "You are aiming to get high reward in the game."
)

AGENT_TEMPLATE = (
    "## Env Instruction: {env_instruction}\n\n"
    "## State Description:\n"
    "Prior to this step, you have completed {step_count} steps.\n"
    "Recent History: Below are the most recent {history_length} observations "
    "and your responses:\n[{history}]\n\n"
    "Current State:\n"
    "You are currently at step {current_step}. "
    "Your current observation is: [{current_observation}]\n\n"
    "## Output Format Requirement:\n"
    "1. Output format is '<answer> [your answer] </answer>' with no extra text.\n"
    "2. Max response length: {max_response_length} words (tokens).\n"
    "Decide the next action:"
)


def create_environment(env_config: EnvironmentConfig) -> BaseEnvironment:
    """Instantiate an environment from its configuration.

    Args:
        env_config: Environment configuration with type and parameters.

    Returns:
        An initialized environment instance.

    Raises:
        ValueError: If the env_type is not registered.
    """
    env_cls = ENV_REGISTRY.get(env_config.env_type)
    if env_cls is None:
        raise ValueError(
            f"Unknown env_type '{env_config.env_type}'. "
            f"Available: {list(ENV_REGISTRY.keys())}"
        )
    return env_cls(
        max_steps=env_config.max_steps,
        format_penalty=env_config.format_penalty,
        **env_config.env_params,
    )


def parse_action(response: str, pattern: Optional[re.Pattern] = None) -> Tuple[str, bool]:
    """Extract an action from the agent's text response.

    Args:
        response: Raw text output from the LLM.
        pattern: Regex pattern with a capture group for the action.

    Returns:
        Tuple of (parsed_action, success). On failure, returns the raw response
        and False.
    """
    pat = pattern or ACTION_PATTERN
    match = pat.search(response)
    if match:
        return match.group(1).strip(), True
    return response.strip(), False


def format_prompt(
    env_instruction: str,
    step_count: int,
    history: str,
    current_observation: str,
    max_response_length: int,
    history_length: int = 5,
) -> str:
    """Format an observation into a prompt for the LLM agent.

    Args:
        env_instruction: Task-specific instructions.
        step_count: Number of steps completed so far.
        history: Formatted history of recent observations and actions.
        current_observation: The current environment observation.
        max_response_length: Maximum response token count.
        history_length: Number of recent history entries shown.

    Returns:
        Formatted prompt string.
    """
    return AGENT_TEMPLATE.format(
        env_instruction=env_instruction,
        step_count=step_count,
        history_length=history_length,
        history=history,
        current_step=step_count + 1,
        current_observation=current_observation,
        max_response_length=max_response_length,
    )


class RolloutManager:
    """Manages trajectory collection across multiple environments.

    Coordinates groups of environments, collects complete trajectories, and
    returns batched results for the training pipeline.

    Args:
        config: Pipeline configuration.
        agent_fn: Callable that takes a prompt string and returns a response string.
            This abstracts the LLM inference step.
        mode: "train" or "val".
    """

    def __init__(
        self,
        config: AgenticPipelineConfig,
        agent_fn: Callable[[str], str],
        mode: str = "train",
    ) -> None:
        self.config = config
        self.agent_fn = agent_fn
        self.mode = mode

        mgr_config = config.train_env_manager if mode == "train" else config.val_env_manager
        self.mgr_config = mgr_config

    def collect_batch(self, batch_size: int) -> List[Trajectory]:
        """Collect a batch of complete trajectories.

        Runs environment groups sequentially (for simplicity). In the full ROLL
        framework, this is parallelized with Ray actors and async scheduling.

        Args:
            batch_size: Number of trajectories to collect.

        Returns:
            List of completed Trajectory objects.
        """
        trajectories: List[Trajectory] = []
        group_idx = 0

        while len(trajectories) < batch_size:
            tag = self._get_tag_for_group(group_idx)
            env_config = self.config.custom_envs.get(tag)
            if env_config is None:
                logger.warning(f"No config for tag '{tag}', skipping group {group_idx}")
                group_idx += 1
                continue

            seed = group_idx * 1000  # Deterministic seed per group
            for _ in range(self.mgr_config.group_size):
                traj = self._run_episode(
                    env_config=env_config,
                    group_id=group_idx,
                    env_tag=tag,
                    seed=seed,
                )
                trajectories.append(traj)
                if len(trajectories) >= batch_size:
                    break

            group_idx += 1

        return trajectories[:batch_size]

    def _run_episode(
        self,
        env_config: EnvironmentConfig,
        group_id: int,
        env_tag: str,
        seed: int,
    ) -> Trajectory:
        """Run a single episode of agent-environment interaction.

        Args:
            env_config: Configuration for this environment instance.
            group_id: Group identifier for variance reduction.
            env_tag: Environment type tag.
            seed: Random seed for this episode.

        Returns:
            Completed Trajectory with all steps and episode reward.
        """
        env = create_environment(env_config)
        observation = env.reset(seed=seed)

        traj = Trajectory(
            traj_id=str(uuid.uuid4()),
            group_id=group_id,
            env_tag=env_tag,
            seed=seed,
        )

        history_items: List[str] = []
        max_tokens = env_config.max_tokens_per_step
        env_instruction = env_config.env_params.get(
            "env_instruction",
            f"You are playing {env_tag}. Choose the best action."
        )

        for step_idx in range(env_config.max_steps):
            # Build history string from recent turns
            history_str = "\n".join(history_items[-5:]) if history_items else "(none)"

            prompt = format_prompt(
                env_instruction=env_instruction,
                step_count=step_idx,
                history=history_str,
                current_observation=observation,
                max_response_length=max_tokens,
            )

            # Get agent response
            response = self.agent_fn(prompt)
            parsed_action, parse_ok = parse_action(response)

            # Step environment
            result = env.step(parsed_action)

            step = TrajectoryStep(
                step_idx=step_idx,
                observation=observation,
                action=response,
                parsed_action=parsed_action,
                reward=result.reward,
                done=result.done,
                info=result.info,
            )
            traj.add_step(step)

            # Update history
            history_items.append(f"Obs: {observation}\nAction: {parsed_action}")
            observation = result.observation

            if result.done:
                break

        traj.episode_reward = env.get_reward()
        return traj

    def _get_tag_for_group(self, group_idx: int) -> str:
        """Determine which environment tag a group index maps to.

        Uses the num_groups_partition to distribute groups across tags.
        """
        cumulative = 0
        for tag, count in zip(self.mgr_config.tags, self.mgr_config.num_groups_partition):
            cumulative += count
            if group_idx < cumulative:
                return tag
        # Wrap around
        return self.mgr_config.tags[group_idx % len(self.mgr_config.tags)]
