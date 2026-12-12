#!/usr/bin/env python
"""Aggregate seed-level experiment results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.io import save_csv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    for metrics_path in Path(args.outputs_root).glob("*/seed_*/test_metrics.json"):
        seed_dir = metrics_path.parent
        experiment_name = seed_dir.parent.name
        seed = int(seed_dir.name.split("_")[-1])
        metrics = __import__("json").load(open(metrics_path, "r", encoding="utf-8"))
        rows.append({"experiment_name": experiment_name, "seed": seed, **metrics})
    if not rows:
        return
    df = pd.DataFrame(rows)
    save_csv(df, Path(args.outputs_root) / "summary_all_results.csv")
    summary = df.groupby("experiment_name").agg(["mean", "std"])
    summary.to_csv(Path(args.outputs_root) / "summary_mean_std.csv")


if __name__ == "__main__":
    main()
