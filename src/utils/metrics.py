"""
Metrics tracking and aggregation for the training pipeline.

Collects per-step metrics (rewards, losses, advantages, timing) and provides
summary statistics for logging and evaluation.

Reference: roll/utils/metrics/ (MetricsManager)
"""

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MetricsTracker:
    """Accumulates and summarizes training metrics across steps.

    Usage:
        tracker = MetricsTracker()
        tracker.log(step=0, metrics={"loss": 0.5, "reward/mean": 1.2})
        tracker.log(step=1, metrics={"loss": 0.4, "reward/mean": 1.5})
        summary = tracker.summarize(last_n=2)
    """

    def __init__(self) -> None:
        self._history: List[Dict[str, Any]] = []
        self._step_to_idx: Dict[int, int] = {}

    def log(self, step: int, metrics: Dict[str, float]) -> None:
        """Record metrics for a training step.

        Args:
            step: Global training step number.
            metrics: Dictionary of metric name to value.
        """
        entry = {"step": step, **metrics}
        self._step_to_idx[step] = len(self._history)
        self._history.append(entry)
        logger.info(f"Step {step}: {_format_metrics(metrics)}")

    def get_step(self, step: int) -> Optional[Dict[str, Any]]:
        """Retrieve metrics for a specific step.

        Args:
            step: Training step to look up.

        Returns:
            Metrics dict or None if step not found.
        """
        idx = self._step_to_idx.get(step)
        if idx is not None:
            return self._history[idx]
        return None

    def summarize(self, last_n: Optional[int] = None) -> Dict[str, float]:
        """Compute summary statistics over recent steps.

        Args:
            last_n: Number of recent steps to include. None for all steps.

        Returns:
            Dictionary with mean values for each metric key.
        """
        entries = self._history[-last_n:] if last_n else self._history
        if not entries:
            return {}

        accum: Dict[str, List[float]] = defaultdict(list)
        for entry in entries:
            for key, val in entry.items():
                if key == "step":
                    continue
                if isinstance(val, (int, float)):
                    accum[key].append(float(val))

        return {key: sum(vals) / len(vals) for key, vals in accum.items()}

    @property
    def num_steps(self) -> int:
        """Number of steps logged."""
        return len(self._history)


def _format_metrics(metrics: Dict[str, float], max_items: int = 8) -> str:
    """Format metrics dictionary into a concise log string."""
    items = list(metrics.items())[:max_items]
    parts = [f"{k}={v:.4f}" for k, v in items]
    suffix = f" (+{len(metrics) - max_items} more)" if len(metrics) > max_items else ""
    return ", ".join(parts) + suffix
