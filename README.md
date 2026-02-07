# Agentic RL Training Pipeline

> Train LLM agents through multi-turn environment interaction using reinforcement learning with trajectory-based or step-based reward optimization.

## Overview

### What is this?

This pipeline trains language model agents to interact with structured environments (puzzle games, web navigation, tool use) over multiple conversation turns, using reinforcement learning to improve their sequential decision-making. Unlike single-turn RLHF which optimizes one-shot responses, this system handles multi-step episodes where the agent observes, acts, receives feedback, and acts again.

### Why use this?

Training LLM agents for multi-turn tasks is challenging because:
- Credit must be assigned across multiple steps (which action mattered?)
- Trajectories have variable lengths and structure
- Different environments need different reward signals

This pipeline solves these problems by providing configurable advantage estimators (GRPO, GiGPO, GAE), group-based variance reduction, and support for both trajectory-level and step-level reward optimization.

### When to use this?

Use this pipeline when you have an instruction-tuned LLM and want to train it as an agent that:
- Interacts with environments over multiple turns (not just single prompt-response)
- Needs to learn sequential decision-making (games, navigation, tool use)
- Requires fine-grained credit assignment across action steps

**Example use cases:**
- Training an agent to solve Sokoban puzzles through multi-step box pushing
- Teaching an LLM to navigate FrozenLake by avoiding holes and reaching goals
- Optimizing web navigation agents that browse, search, and select products
- Training tool-use agents that chain multiple API calls to solve problems

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-alibaba-roll-agentic-rl-training-pipeline.git
cd workflow-alibaba-roll-agentic-rl-training-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with demo defaults (5 steps, batch=16, random agent)
python scripts/train.py

# Run with a configuration file
python scripts/train.py --config config/default.yaml

# Override parameters via CLI
python scripts/train.py --max-steps 100 --rollout-batch-size 32

# Run evaluation
python scripts/evaluate.py --num-episodes 50

# Run tests
python tests/test_environments.py
python tests/test_rewards.py
python tests/test_training.py
```

---

## Project Structure

```
workflow-alibaba-roll-agentic-rl-training-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default training configuration
│   └── experiments/
│       ├── sokoban_grpo.yaml           # Sokoban with GRPO advantage estimation
│       └── frozen_lake_gigpo.yaml      # FrozenLake with GiGPO step-wise rewards
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── pipeline_config.py          # Configuration dataclasses and YAML loader
│   ├── environments/
│   │   ├── __init__.py
│   │   ├── base_env.py                 # Abstract environment interface
│   │   ├── sokoban_env.py              # Sokoban puzzle environment
│   │   └── frozen_lake_env.py          # FrozenLake navigation environment
│   ├── rollout/
│   │   ├── __init__.py
│   │   ├── trajectory.py               # Trajectory and step data structures
│   │   └── rollout_manager.py          # Multi-turn rollout collection
│   ├── rewards/
│   │   ├── __init__.py
│   │   └── reward_computation.py       # Reward normalization, discounted returns
│   ├── training/
│   │   ├── __init__.py
│   │   ├── advantage.py                # GAE, REINFORCE, GRPO advantage estimators
│   │   └── policy_loss.py              # PPO clipped surrogate loss
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py                  # Training metrics tracking
│       └── logging_utils.py            # Logging configuration
├── scripts/
│   ├── train.py                        # Main training entry point
│   └── evaluate.py                     # Evaluation script
└── tests/
    ├── __init__.py
    ├── test_environments.py            # Environment unit tests
    ├── test_rewards.py                 # Reward computation tests
    └── test_training.py                # Advantage and loss tests
```

**Why this structure?** This is an ML training workflow, so the code is organized by pipeline responsibility: environments define the tasks, rollout handles data collection, rewards process signals, and training optimizes the policy. This separation matches the 8-step execution flow of the original ROLL agentic pipeline and makes each component independently testable.

---

## Configuration

Configuration is managed via YAML files with a hierarchical dataclass structure. See `config/default.yaml` for a complete example.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pretrain` | HuggingFace model name or path | `Qwen/Qwen2.5-0.5B-Instruct` |
| `adv_estimator` | Advantage algorithm: `grpo`, `gigpo`, `gae`, `reinforce`, `step_reinforce`, `agentic_reinforce` | `grpo` |
| `rollout_batch_size` | Trajectories per training step | `1024` |
| `max_steps` | Total training steps | `1024` |
| `sequence_length` | Maximum total sequence length (all turns) | `8192` |
| `init_kl_coef` | KL penalty coefficient (0 disables) | `0.0` |
| `gamma` | Discount factor for return computation | `1.0` |
| `advantage_clip` | Clip advantages to [-clip, +clip] | `0.2` |
| `whiten_advantages` | Whiten advantages within batch | `true` |
| `episode_reward_weight` | Weight for episode-level reward (GiGPO) | `1.0` |
| `step_reward_weight` | Weight for step-level reward (GiGPO) | `1.0` |
| `step_reward_gamma` | Discount factor for step returns | `0.95` |
| `ratio_type` | Policy ratio: `token` (PPO) or `segment` (GSPO) | `token` |

### Environment Configuration

Each environment is defined under `custom_envs`:

```yaml
custom_envs:
  SimpleSokoban:
    env_type: "sokoban"
    max_steps: 10
    max_tokens_per_step: 128
    format_penalty: -0.05
    env_params:
      dim_room: [6, 6]
      num_boxes: 1
```

### Advantage Estimators

| Estimator | Description | When to use |
|-----------|-------------|-------------|
| `grpo` | Group-relative: normalizes rewards within trajectory groups | Default choice, works well for most tasks |
| `gigpo` | State-level: step-wise credit + episode reward | Tasks needing fine-grained per-step credit |
| `gae` | Generalized Advantage Estimation with critic | When you have a value function network |
| `reinforce` | Standard REINFORCE with baselines | Simple tasks, fast iteration |
| `step_reinforce` | Discounted step returns as advantages | Step-reward-heavy environments |
| `agentic_reinforce` | Segment-aware REINFORCE | Variable-length multi-turn tasks |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows an 8-step workflow:

1. **Configuration**: Load YAML config defining model, environments, and hyperparameters
2. **Environment Setup**: Initialize environment instances grouped for variance reduction
3. **Worker Initialization**: Set up rollout schedulers (simplified here; uses Ray actors in ROLL)
4. **Trajectory Collection**: Run multi-turn agent-environment loops collecting complete episodes
5. **Reward Computation**: Normalize and combine episode-level and step-level rewards
6. **Advantage Estimation**: Compute advantages using GRPO, GiGPO, GAE, or REINFORCE
7. **Policy Optimization**: Update the actor with clipped PPO loss
8. **Validation & Checkpointing**: Evaluate on held-out environments and save checkpoints

### Adding a Custom Environment

Implement the `BaseEnvironment` interface:

```python
from src.environments.base_env import BaseEnvironment, StepResult

class MyEnv(BaseEnvironment):
    def reset(self, seed=None):
        return "initial observation"

    def step(self, action):
        return StepResult(
            observation="new state",
            reward=0.5,
            done=False,
            info={},
        )

    def get_reward(self):
        return 1.0
```

Register it in `src/rollout/rollout_manager.py`:

```python
from src.environments.my_env import MyEnv
ENV_REGISTRY["my_env"] = MyEnv
```

### Scaling to Full Distributed Training

This repository provides the algorithmic components. For distributed GPU training with
model parallelism (Megatron, DeepSpeed, vLLM), use the full
[ROLL framework](https://github.com/alibaba/ROLL) which adds:

- Ray-based distributed worker orchestration
- vLLM/SGLang for high-throughput LLM inference
- Megatron-Core for tensor/pipeline parallel training
- Async parallel rollout at environment granularity

---

## Development

### Running Tests

```bash
# Run all tests
python tests/test_environments.py
python tests/test_rewards.py
python tests/test_training.py

# Or with pytest
pip install pytest
pytest tests/
```

### Code Style

- Python 3.10+ with type hints on all functions
- PEP 8 naming (snake_case for functions, PascalCase for classes)
- Docstrings on all public APIs
- 119 character line length

---

## References

- [ROLL Repository](https://github.com/alibaba/ROLL) - The full distributed RL training framework this workflow is extracted from
- [ROLL Technical Report](https://arxiv.org/abs/2506.06122) - System design and benchmarks
- [Let It Flow: Agentic RL Report](https://arxiv.org/abs/2512.24873) - Agentic training methodology
- [ROLL Documentation](https://alibaba.github.io/ROLL/) - User guides and API reference

---

## License

This project is provided for educational and reference purposes. See the [ROLL repository](https://github.com/alibaba/ROLL) for the original license terms.
