"""Bootstrap confidence intervals."""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np


def bootstrap_metric(
    y_true: np.ndarray,
    probs: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    num_samples: int = 1000,
    seed: int = 1,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    values = []
    n = len(y_true)
    for _ in range(num_samples):
        idx = rng.integers(0, n, size=n)
        values.append(metric_fn(y_true[idx], probs[idx]))
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "ci_low": float(np.percentile(values, 2.5)),
        "ci_high": float(np.percentile(values, 97.5)),
    }
