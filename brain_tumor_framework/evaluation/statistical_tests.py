"""Statistical significance helpers across seeds."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import ttest_rel, wilcoxon


def paired_tests(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    if len(a) != len(b):
        raise ValueError("Arrays must have the same length for paired tests")
    t_stat, t_p = ttest_rel(a, b)
    try:
        w_stat, w_p = wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    return {
        "ttest_stat": float(t_stat),
        "ttest_pvalue": float(t_p),
        "wilcoxon_stat": float(w_stat) if not np.isnan(w_stat) else np.nan,
        "wilcoxon_pvalue": float(w_p) if not np.isnan(w_p) else np.nan,
    }
