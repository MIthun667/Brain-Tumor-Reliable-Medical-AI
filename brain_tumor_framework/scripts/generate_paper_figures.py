#!/usr/bin/env python
"""Collect summary figures for paper use."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.io import ensure_dir
from utils.plotting import plot_bar


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    summary_csv = Path(args.outputs_root) / "summary_all_results.csv"
    if not summary_csv.exists():
        raise FileNotFoundError("Run summarize_results.py first.")
    df = pd.read_csv(summary_csv)
    out_dir = ensure_dir(Path(args.outputs_root) / "paper_figures")
    grouped = df.groupby("experiment_name")["auroc"].mean().sort_values(ascending=False)
    plot_bar(grouped.index.tolist(), grouped.values.tolist(), out_dir / "experiment_auroc_comparison.png", ylabel="AUROC", title="Experiment Comparison")
    grouped = df.groupby("experiment_name")["f1"].mean().sort_values(ascending=False)
    plot_bar(grouped.index.tolist(), grouped.values.tolist(), out_dir / "experiment_f1_comparison.png", ylabel="F1", title="Experiment Comparison")


if __name__ == "__main__":
    main()
