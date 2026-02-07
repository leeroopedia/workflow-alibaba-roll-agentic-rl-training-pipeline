"""
Configuration dataclasses for the Agentic RL Training Pipeline.

Defines the hierarchical configuration structure used to set up environments,
training hyperparameters, reward normalization, and generation settings.

Reference: roll/pipeline/agentic/agentic_config.py (AgenticConfig)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml


@dataclass
class GenerationConfig:
    """Controls LLM text generation during environment rollouts.

    Args:
        max_new_tokens: Maximum tokens per generation step.
        temperature: Sampling temperature (higher = more random).
        top_p: Nucleus sampling threshold.
        top_k: Top-k sampling parameter.
    """

    max_new_tokens: int = 128
    temperature: float = 0.99
    top_p: float = 0.99
    top_k: int = 100


@dataclass
class EnvironmentConfig:
    """Configuration for a single environment type.

    Args:
        env_type: Environment class identifier (e.g. "sokoban", "frozen_lake", "webshop").
        max_steps: Maximum action steps per trajectory.
        max_tokens_per_step: Token budget for a single agent response.
        format_penalty: Reward penalty applied for malformed agent output.
        env_params: Extra environment-specific parameters (grid size, slipperiness, etc.).
    """

    env_type: str = "sokoban"
    max_steps: int = 10
    max_tokens_per_step: int = 128
    format_penalty: float = -0.05
    env_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvironmentManagerConfig:
    """Controls how environments are grouped and parallelized.

    Args:
        num_env_groups: Number of independent environment groups.
        group_size: Episodes per group (for variance reduction via shared seeds).
        max_env_num_per_worker: Maximum environments assigned to a single worker process.
        tags: List of environment type tags to use.
        num_groups_partition: Distribution of groups across environment tags.
        generating_args: Generation parameters for this manager.
    """

    num_env_groups: int = 128
    group_size: int = 8
    max_env_num_per_worker: int = 16
    tags: List[str] = field(default_factory=lambda: ["SimpleSokoban"])
    num_groups_partition: List[int] = field(default_factory=lambda: [128])
    generating_args: GenerationConfig = field(default_factory=GenerationConfig)


@dataclass
class RewardNormalizationConfig:
    """Settings for normalizing rewards across trajectory groups.

    Args:
        grouping: How to group rewards for normalization ("batch", "traj_group_id", "tags").
        norm_mean_type: Whether to subtract mean ("batch", "group", or None).
        norm_std_type: Whether to divide by std ("batch", "group", or None).
        reward_clip: Clip normalized rewards to [-clip, +clip]. 0 disables clipping.
    """

    grouping: str = "traj_group_id"
    norm_mean_type: Optional[Literal["batch", "group"]] = "group"
    norm_std_type: Optional[Literal["batch", "group"]] = "group"
    reward_clip: float = 0.0


@dataclass
class TrainingConfig:
    """Hyperparameters for the actor policy optimization step.

    Args:
        learning_rate: Optimizer learning rate.
        per_device_train_batch_size: Micro-batch size per GPU.
        gradient_accumulation_steps: Number of micro-batches before an optimizer step.
        max_grad_norm: Gradient clipping norm.
        warmup_steps: Linear warmup steps for the learning rate scheduler.
        lr_scheduler_type: Scheduler type (cosine, linear, constant).
        ppo_epochs: Number of PPO update epochs per rollout batch.
        pg_clip: PPO probability ratio clip range.
    """

    learning_rate: float = 1e-6
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 64
    max_grad_norm: float = 1.0
    warmup_steps: int = 10
    lr_scheduler_type: str = "cosine"
    ppo_epochs: int = 1
    pg_clip: float = 0.2


@dataclass
class AgenticPipelineConfig:
    """Top-level configuration for the Agentic RL Training Pipeline.

    Args:
        pretrain: HuggingFace model name or path to the pretrained checkpoint.
        adv_estimator: Advantage estimator algorithm (grpo, gigpo, gae, reinforce, step_reinforce,
            agentic_reinforce).
        rollout_batch_size: Number of trajectories collected per training step.
        val_batch_size: Number of trajectories for validation.
        sequence_length: Maximum total sequence length (prompt + all turns).
        max_steps: Total training steps.
        eval_steps: Evaluate every N steps (0 to disable).
        save_steps: Checkpoint every N steps.
        init_kl_coef: Initial KL penalty coefficient (0 to disable KL penalty).
        gamma: Discount factor for return computation.
        advantage_clip: Clip advantages to [-clip, +clip]. None to disable.
        whiten_advantages: Whether to whiten advantages within a batch.
        episode_reward_weight: Weight for episode-level reward (used in GiGPO).
        step_reward_weight: Weight for step-level reward (used in GiGPO).
        step_reward_gamma: Discount factor specifically for step-level returns.
        ratio_type: How to compute policy ratios ("token" or "segment" for GSPO).
        seed: Random seed for reproducibility.
        output_dir: Directory for checkpoints and logs.
        custom_envs: Mapping from environment tag to EnvironmentConfig.
        train_env_manager: Training environment manager settings.
        val_env_manager: Validation environment manager settings.
        reward_normalization: Reward normalization settings.
        training: Actor optimization hyperparameters.
    """

    pretrain: str = "Qwen/Qwen2.5-0.5B-Instruct"
    adv_estimator: str = "grpo"
    rollout_batch_size: int = 1024
    val_batch_size: int = 1024
    sequence_length: int = 8192
    max_steps: int = 1024
    eval_steps: int = 10
    save_steps: int = 100
    init_kl_coef: float = 0.0
    gamma: float = 1.0
    advantage_clip: Optional[float] = 0.2
    whiten_advantages: bool = True
    episode_reward_weight: float = 1.0
    step_reward_weight: float = 1.0
    step_reward_gamma: float = 0.95
    ratio_type: str = "token"
    seed: int = 42
    output_dir: str = "./output"

    custom_envs: Dict[str, EnvironmentConfig] = field(default_factory=lambda: {
        "SimpleSokoban": EnvironmentConfig(
            env_type="sokoban",
            max_steps=10,
            format_penalty=-0.05,
            env_params={"dim_room": [6, 6], "num_boxes": 1},
        ),
        "FrozenLake": EnvironmentConfig(
            env_type="frozen_lake",
            max_steps=10,
            format_penalty=-0.01,
            env_params={"is_slippery": False},
        ),
    })

    train_env_manager: EnvironmentManagerConfig = field(
        default_factory=lambda: EnvironmentManagerConfig(
            num_env_groups=128,
            group_size=8,
            max_env_num_per_worker=16,
            tags=["SimpleSokoban"],
            num_groups_partition=[128],
            generating_args=GenerationConfig(max_new_tokens=128, temperature=0.99),
        )
    )

    val_env_manager: EnvironmentManagerConfig = field(
        default_factory=lambda: EnvironmentManagerConfig(
            num_env_groups=256,
            group_size=1,
            max_env_num_per_worker=32,
            tags=["SimpleSokoban", "FrozenLake"],
            num_groups_partition=[128, 128],
            generating_args=GenerationConfig(max_new_tokens=128, temperature=0.2),
        )
    )

    reward_normalization: RewardNormalizationConfig = field(
        default_factory=RewardNormalizationConfig
    )

    training: TrainingConfig = field(default_factory=TrainingConfig)

    def validate(self) -> None:
        """Validate configuration consistency.

        Raises:
            ValueError: If rollout_batch_size is not divisible by group_size, or other
                constraint violations.
        """
        gs = self.train_env_manager.group_size
        if self.rollout_batch_size % gs != 0:
            raise ValueError(
                f"rollout_batch_size ({self.rollout_batch_size}) must be divisible by "
                f"train_env_manager.group_size ({gs})."
            )

        valid_estimators = {"grpo", "gigpo", "gae", "reinforce", "step_reinforce", "agentic_reinforce"}
        if self.adv_estimator not in valid_estimators:
            raise ValueError(
                f"adv_estimator must be one of {valid_estimators}, got '{self.adv_estimator}'."
            )

        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}.")


def load_config(config_path: str) -> AgenticPipelineConfig:
    """Load pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        AgenticPipelineConfig: Parsed and validated configuration.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    # Parse nested dataclasses
    gen_train = GenerationConfig(**raw.get("train_env_manager", {}).pop("generating_args", {}))
    gen_val = GenerationConfig(**raw.get("val_env_manager", {}).pop("generating_args", {}))

    train_mgr = EnvironmentManagerConfig(**raw.pop("train_env_manager", {}), generating_args=gen_train)
    val_mgr = EnvironmentManagerConfig(**raw.pop("val_env_manager", {}), generating_args=gen_val)

    reward_norm = RewardNormalizationConfig(**raw.pop("reward_normalization", {}))
    training = TrainingConfig(**raw.pop("training", {}))

    env_dicts = raw.pop("custom_envs", {})
    custom_envs = {name: EnvironmentConfig(**cfg) for name, cfg in env_dicts.items()}

    config = AgenticPipelineConfig(
        **raw,
        train_env_manager=train_mgr,
        val_env_manager=val_mgr,
        reward_normalization=reward_norm,
        training=training,
        custom_envs=custom_envs,
    )
    config.validate()
    return config
