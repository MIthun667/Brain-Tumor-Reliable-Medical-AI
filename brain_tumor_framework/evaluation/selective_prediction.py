"""Selective prediction and risk-coverage analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List


def compute_risk_coverage_curve(
    correctness: np.ndarray,
    confidence: np.ndarray,
    steps: int = 100
) -> pd.DataFrame:
    """
    Computes the accuracy-coverage (and risk-coverage) curve.
    Correctness: 1 if prediction is correct, 0 otherwise.
    Confidence: Scaled confidence (e.g., max probability or 1 - uncertainty).
    """
    # Sort samples by confidence descending
    order = np.argsort(-confidence)
    correctness = correctness[order]
    
    coverages = np.linspace(0.05, 1.0, steps)
    results = []
    
    for coverage in coverages:
        # Keep the top coverage fraction of samples
        n_samples = max(1, int(len(correctness) * coverage))
        subset = correctness[:n_samples]
        
        accuracy = np.mean(subset)
        risk = 1.0 - accuracy
        
        results.append({
            "coverage": float(coverage),
            "accuracy": float(accuracy),
            "risk": float(risk)
        })
        
    return pd.DataFrame(results)


def compute_aurc(curve_df: pd.DataFrame) -> float:
    """Computes Area Under the Risk-Coverage Curve (AURC)."""
    return float(curve_df["risk"].mean())


def compute_selective_metrics_at_coverages(
    correctness: np.ndarray,
    confidence: np.ndarray,
    coverages: List[float] = [0.5, 0.7, 0.9, 0.95]
) -> Dict[str, float]:
    """Computes selective accuracy at specified coverage levels."""
    order = np.argsort(-confidence)
    correctness = correctness[order]
    
    metrics = {}
    for cov in coverages:
        n = max(1, int(len(correctness) * cov))
        acc = np.mean(correctness[:n])
        metrics[f"selective_acc_{int(cov*100)}%_coverage"] = float(acc)
        
    return metrics
