#!/usr/bin/env python
"""Generate markdown and CSV tables for paper reporting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.io import ensure_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    outputs_root = Path(args.outputs_root)
    summary_csv = outputs_root / "summary_all_results.csv"
    if not summary_csv.exists():
        raise FileNotFoundError("Run summarize_results.py first.")
    df = pd.read_csv(summary_csv)
    grouped = df.groupby("experiment_name")[["accuracy", "f1", "auroc", "auprc", "ece", "aurc"]].agg(["mean", "std"])
    out_dir = ensure_dir(outputs_root / "paper_tables")
    grouped.to_csv(out_dir / "main_results.csv")
    md = grouped.round(4).to_markdown()
    with open(out_dir / "main_results.md", "w", encoding="utf-8") as f:
        f.write(md + "\n")
    ablation = df[["experiment_name", "seed", "accuracy", "f1", "auroc", "auprc", "threshold"]].copy()
    ablation.to_csv(out_dir / "ablation_results.csv", index=False)
    with open(out_dir / "ablation_results.md", "w", encoding="utf-8") as f:
        f.write(ablation.round(4).to_markdown(index=False) + "\n")
    with open(out_dir / "ablation_summary.txt", "w", encoding="utf-8") as f:
        f.write("Ablation summary generated from summary_all_results.csv\n")


if __name__ == "__main__":
    main()
