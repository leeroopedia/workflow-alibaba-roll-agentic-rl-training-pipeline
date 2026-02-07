#!/usr/bin/env python3
"""
Main entry point for the Agentic RL Training Pipeline.

Runs the full pipeline: configuration loading, environment setup,
trajectory rollout, reward computation, advantage estimation, and
policy optimization in a training loop.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --max-steps 100
    python scripts/train.py --help

Note:
    This is a demonstration script that simulates the pipeline with a random
    agent. For real training with an LLM, integrate your model inference in
    the agent_fn callback or use the full ROLL framework with Ray-based
    distributed workers.
"""

import argparse
import logging
import random
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.pipeline_config import AgenticPipelineConfig, load_config
from src.rewards.reward_computation import compute_response_level_rewards
from src.rollout.rollout_manager import RolloutManager
from src.utils.logging_utils import setup_logging
from src.utils.metrics import MetricsTracker

logger = logging.getLogger(__name__)


def random_agent(prompt: str) -> str:
    """A simple random agent for demonstration purposes.

    Randomly selects an action from the available set and wraps it in
    the expected <answer> tag format.

    Args:
        prompt: The formatted observation prompt.

    Returns:
        Response string in the format '<answer>ACTION</answer>'.
    """
    actions = ["up", "down", "left", "right"]
    return f"<answer>{random.choice(actions)}</answer>"


def run_pipeline(config: AgenticPipelineConfig) -> None:
    """Execute the agentic RL training pipeline.

    Follows the 8-step workflow:
    1. Environment Setup and Configuration (done via config loading)
    2. Environment and Dataset Preparation (done in RolloutManager)
    3. Distributed Worker Initialization (simplified here - single process)
    4. Trajectory Collection (Rollout)
    5. Reward Computation and Return Estimation
    6. Advantage Estimation
    7. Policy Optimization (simulated)
    8. Validation and Checkpointing

    Args:
        config: Validated pipeline configuration.
    """
    logger.info("=" * 60)
    logger.info("Agentic RL Training Pipeline")
    logger.info("=" * 60)
    logger.info(f"Model: {config.pretrain}")
    logger.info(f"Advantage estimator: {config.adv_estimator}")
    logger.info(f"Rollout batch size: {config.rollout_batch_size}")
    logger.info(f"Max steps: {config.max_steps}")
    logger.info(f"Environments: {list(config.custom_envs.keys())}")
    logger.info("")

    metrics_tracker = MetricsTracker()

    # Step 2-3: Set up rollout managers (train + val)
    train_rollout = RolloutManager(config, agent_fn=random_agent, mode="train")
    val_rollout = RolloutManager(config, agent_fn=random_agent, mode="val")

    # Training loop
    for step in range(config.max_steps):
        step_metrics: dict = {}

        # ── Step 4: Trajectory Collection ──
        logger.info(f"Step {step}: Collecting {config.rollout_batch_size} trajectories...")
        trajectories = train_rollout.collect_batch(config.rollout_batch_size)

        success_rate = sum(1 for t in trajectories if t.is_success) / len(trajectories)
        avg_episode_reward = sum(t.episode_reward for t in trajectories) / len(trajectories)
        avg_steps = sum(t.num_steps for t in trajectories) / len(trajectories)

        step_metrics["rollout/success_rate"] = success_rate
        step_metrics["rollout/episode_reward_mean"] = avg_episode_reward
        step_metrics["rollout/avg_steps"] = avg_steps

        # ── Step 5: Reward Computation ──
        rewards, reward_metrics = compute_response_level_rewards(
            trajectories=trajectories,
            adv_estimator=config.adv_estimator,
            episode_reward_weight=config.episode_reward_weight,
            step_reward_weight=config.step_reward_weight,
            step_reward_gamma=config.step_reward_gamma,
            reward_clip=config.reward_normalization.reward_clip if config.reward_normalization.reward_clip > 0 else None,
        )
        step_metrics.update({f"reward/{k}": v for k, v in reward_metrics.items()})

        # ── Step 6: Advantage Estimation ──
        # In the full pipeline, this operates on tokenized sequences with masks.
        # Here we log the reward statistics as a proxy.
        step_metrics["advantage/reward_std"] = rewards.std().item() if rewards.numel() > 1 else 0.0

        # ── Step 7: Policy Optimization ──
        # In the full pipeline, this involves PPO/GRPO loss computation,
        # gradient accumulation, and weight synchronization.
        step_metrics["actor/simulated_loss"] = 1.0 / (step + 1)

        # ── Step 8: Validation ──
        if config.eval_steps > 0 and step % config.eval_steps == 0:
            val_batch_size = min(config.val_batch_size, 32)  # Keep demo fast
            val_trajs = val_rollout.collect_batch(val_batch_size)
            val_success = sum(1 for t in val_trajs if t.is_success) / len(val_trajs)
            val_reward = sum(t.episode_reward for t in val_trajs) / len(val_trajs)
            step_metrics["val/success_rate"] = val_success
            step_metrics["val/episode_reward_mean"] = val_reward
            logger.info(
                f"  Validation: success_rate={val_success:.3f}, "
                f"reward_mean={val_reward:.3f}"
            )

        # ── Checkpointing ──
        if config.save_steps > 0 and step % config.save_steps == 0 and step > 0:
            logger.info(f"  Checkpoint at step {step} (simulated)")

        metrics_tracker.log(step=step, metrics=step_metrics)

    # Final summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("Training Complete")
    logger.info("=" * 60)
    summary = metrics_tracker.summarize(last_n=min(10, config.max_steps))
    for key, val in sorted(summary.items()):
        logger.info(f"  {key}: {val:.4f}")


def main() -> None:
    """Parse arguments and run the pipeline."""
    parser = argparse.ArgumentParser(
        description="Agentic RL Training Pipeline for LLM agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file. Uses built-in defaults if not specified.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override max_steps from config.",
    )
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=None,
        help="Override rollout_batch_size from config.",
    )
    parser.add_argument(
        "--adv-estimator",
        type=str,
        default=None,
        choices=["grpo", "gigpo", "gae", "reinforce", "step_reinforce", "agentic_reinforce"],
        help="Override advantage estimator.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level.",
    )

    args = parser.parse_args()
    setup_logging(level=args.log_level)

    # Load or create config
    if args.config:
        config = load_config(args.config)
    else:
        # Use small defaults for demo
        config = AgenticPipelineConfig(
            max_steps=5,
            rollout_batch_size=16,
            val_batch_size=8,
            eval_steps=2,
            save_steps=5,
        )
        logger.info("No config file specified. Using demo defaults (5 steps, batch=16).")

    # Apply CLI overrides
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    if args.rollout_batch_size is not None:
        config.rollout_batch_size = args.rollout_batch_size
    if args.adv_estimator is not None:
        config.adv_estimator = args.adv_estimator

    config.validate()
    run_pipeline(config)


if __name__ == "__main__":
    main()
