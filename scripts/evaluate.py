#!/usr/bin/env python3
"""
Evaluate an agent on configured environments.

Runs validation rollouts and reports per-environment success rates,
average rewards, and trajectory statistics.

Usage:
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --num-episodes 100
    python scripts/evaluate.py --help
"""

import argparse
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.pipeline_config import AgenticPipelineConfig, load_config
from src.rollout.rollout_manager import RolloutManager
from src.rollout.trajectory import Trajectory
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def random_agent(prompt: str) -> str:
    """Random agent for demonstration."""
    actions = ["up", "down", "left", "right"]
    return f"<answer>{random.choice(actions)}</answer>"


def compute_eval_metrics(trajectories: List[Trajectory]) -> Dict[str, float]:
    """Compute evaluation metrics from a list of trajectories.

    Args:
        trajectories: Completed trajectories.

    Returns:
        Dictionary of metric name to value.
    """
    if not trajectories:
        return {}

    n = len(trajectories)
    metrics: Dict[str, float] = {
        "num_episodes": float(n),
        "success_rate": sum(1 for t in trajectories if t.is_success) / n,
        "episode_reward/mean": sum(t.episode_reward for t in trajectories) / n,
        "episode_reward/max": max(t.episode_reward for t in trajectories),
        "episode_reward/min": min(t.episode_reward for t in trajectories),
        "trajectory_length/mean": sum(t.num_steps for t in trajectories) / n,
        "trajectory_length/max": float(max(t.num_steps for t in trajectories)),
        "trajectory_length/min": float(min(t.num_steps for t in trajectories)),
    }
    return metrics


def main() -> None:
    """Parse arguments and run evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate agent on agentic environments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--num-episodes", type=int, default=32, help="Number of evaluation episodes.")
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    setup_logging(level=args.log_level)

    if args.config:
        config = load_config(args.config)
    else:
        config = AgenticPipelineConfig(
            val_batch_size=args.num_episodes,
        )

    logger.info("=" * 60)
    logger.info("Agentic RL Evaluation")
    logger.info("=" * 60)
    logger.info(f"Evaluating {args.num_episodes} episodes")
    logger.info(f"Environments: {list(config.custom_envs.keys())}")

    val_rollout = RolloutManager(config, agent_fn=random_agent, mode="val")
    trajectories = val_rollout.collect_batch(args.num_episodes)

    # Overall metrics
    overall_metrics = compute_eval_metrics(trajectories)
    logger.info("\n--- Overall Results ---")
    for key, val in sorted(overall_metrics.items()):
        logger.info(f"  {key}: {val:.4f}")

    # Per-environment metrics
    by_env: Dict[str, List[Trajectory]] = defaultdict(list)
    for traj in trajectories:
        by_env[traj.env_tag].append(traj)

    for env_tag, env_trajs in sorted(by_env.items()):
        env_metrics = compute_eval_metrics(env_trajs)
        logger.info(f"\n--- {env_tag} ({len(env_trajs)} episodes) ---")
        for key, val in sorted(env_metrics.items()):
            logger.info(f"  {key}: {val:.4f}")

    logger.info("\nEvaluation complete.")


if __name__ == "__main__":
    main()
