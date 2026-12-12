"""Publication-grade binary classification metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


from scipy.special import expit


def compute_binary_metrics(
    y_true: np.ndarray,
    y_logits: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Computes a comprehensive set of binary classification metrics with numerical stability.
    """
    # Use scipy's expit for numerically stable sigmoid
    y_prob = expit(y_logits.astype(np.float64))
    y_pred = (y_prob >= threshold).astype(int)

    # Ensure 1D arrays
    y_true = y_true.flatten()
    y_prob = y_prob.flatten()
    y_pred = y_pred.flatten()

    # Check for single-class cases to avoid sklearn warnings
    unique_true = np.unique(y_true)
    has_both_classes = len(unique_true) > 1

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both_classes else float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.5,
        "auprc": float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0,
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both_classes else 0.0,
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)) if has_both_classes else 0.0,
        "brier": float(brier_score_loss(y_true, y_prob)),
    }

    # Specificity
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return metrics


def optimize_threshold(y_true: np.ndarray, y_logits: np.ndarray, metric: str = "f1") -> float:
    """
    Finds the optimal threshold on a validation set to maximize a specific metric.
    """
    # Use scipy's expit for numerically stable sigmoid
    y_prob = expit(y_logits.astype(np.float64))
    thresholds = np.linspace(0.01, 0.99, 100)
    best_val = -1.0
    best_threshold = 0.5

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        if metric == "f1":
            val = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "accuracy":
            val = accuracy_score(y_true, y_pred)
        elif metric == "mcc":
            val = matthews_corrcoef(y_true, y_pred)
        else:
            val = f1_score(y_true, y_pred, zero_division=0)
        
        if val > best_val:
            best_val = val
            best_threshold = t
            
    return float(best_threshold)
