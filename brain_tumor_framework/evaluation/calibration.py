"""Calibration analysis and temperature scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.optimize
from typing import Dict, Tuple


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_bins: int = 15
) -> Dict[str, float]:
    """
    Computes Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).
    """
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    bin_indices = np.digitize(y_prob, bins) - 1
    
    ece = 0.0
    mce = 0.0
    total_count = len(y_true)
    
    for i in range(num_bins):
        mask = bin_indices == i
        if np.any(mask):
            bin_count = np.sum(mask)
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            diff = np.abs(bin_acc - bin_conf)
            ece += (bin_count / total_count) * diff
            mce = max(mce, diff)
            
    return {"ece": float(ece), "mce": float(mce)}


def get_reliability_diagram_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_bins: int = 15
) -> pd.DataFrame:
    """Returns data needed for plotting a reliability diagram."""
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    bin_indices = np.digitize(y_prob, bins) - 1
    
    data = []
    for i in range(num_bins):
        mask = bin_indices == i
        if np.any(mask):
            data.append({
                "bin_midpoint": (bins[i] + bins[i+1]) / 2,
                "accuracy": np.mean(y_true[mask]),
                "confidence": np.mean(y_prob[mask]),
                "count": np.sum(mask)
            })
    return pd.DataFrame(data)


class TemperatureScaler:
    """Optimizes temperature to calibrate model probabilities."""
    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        """Find optimal temperature using NLL on validation set."""
        def objective(t):
            t = t[0]
            scaled_logits = logits / t
            probs = 1.0 / (1.0 + np.exp(-scaled_logits))
            probs = np.clip(probs, 1e-7, 1 - 1e-7)
            nll = -np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))
            return nll

        res = scipy.optimize.minimize(objective, x0=[1.0], bounds=[(0.01, 10.0)], method='L-BFGS-B')
        self.temperature = float(res.x[0])
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return logits / self.temperature
