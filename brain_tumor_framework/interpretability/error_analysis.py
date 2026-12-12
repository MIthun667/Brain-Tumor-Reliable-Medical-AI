"""Error analysis montages and distribution plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from utils.io import ensure_dir
from utils.plotting import plot_histogram


def _load_vis_image(path: str):
    img = Image.open(path).convert("L").convert("RGB")
    return np.asarray(img)


def _make_gallery(df: pd.DataFrame, path: str | Path, title: str, top_k: int = 16) -> None:
    df = df.head(top_k)
    if df.empty:
        return
    cols = 4
    rows = int(np.ceil(len(df) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = np.atleast_1d(axes).reshape(rows, cols)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes.ravel(), df.iterrows()):
        ax.imshow(_load_vis_image(row["filepath"]), cmap="gray")
        ax.set_title(f"T:{row['true_label']} P:{row['pred_label']}\nC:{row['confidence']:.2f} H:{row['uncertainty_entropy']:.2f}")
        ax.axis("off")
    fig.suptitle(title)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run_error_analysis(pred_df: pd.DataFrame, out_dir: str | Path, top_k: int = 16):
    out_dir = ensure_dir(out_dir)
    false_pos = pred_df[(pred_df["true_label"] == 0) & (pred_df["pred_label"] == 1)].sort_values("confidence", ascending=False)
    false_neg = pred_df[(pred_df["true_label"] == 1) & (pred_df["pred_label"] == 0)].sort_values("confidence", ascending=False)
    high_unc_correct = pred_df[pred_df["correctness"] == 1].sort_values("uncertainty_entropy", ascending=False)
    high_unc_incorrect = pred_df[pred_df["correctness"] == 0].sort_values("uncertainty_entropy", ascending=False)
    _make_gallery(false_pos, Path(out_dir) / "top_false_positives.png", "Top False Positives", top_k)
    _make_gallery(false_neg, Path(out_dir) / "top_false_negatives.png", "Top False Negatives", top_k)
    _make_gallery(high_unc_correct, Path(out_dir) / "highest_uncertainty_correct.png", "Highest Uncertainty Correct", top_k)
    _make_gallery(high_unc_incorrect, Path(out_dir) / "highest_uncertainty_incorrect.png", "Highest Uncertainty Incorrect", top_k)
    plot_histogram(pred_df.loc[pred_df["correctness"] == 1, "confidence"], Path(out_dir) / "confidence_correct.png", xlabel="Confidence", title="Confidence for Correct Predictions")
    plot_histogram(pred_df.loc[pred_df["correctness"] == 0, "confidence"], Path(out_dir) / "confidence_incorrect.png", xlabel="Confidence", title="Confidence for Incorrect Predictions")
    plot_histogram(pred_df.loc[pred_df["correctness"] == 1, "uncertainty_entropy"], Path(out_dir) / "uncertainty_correct.png", xlabel="Entropy", title="Uncertainty for Correct Predictions")
    plot_histogram(pred_df.loc[pred_df["correctness"] == 0, "uncertainty_entropy"], Path(out_dir) / "uncertainty_incorrect.png", xlabel="Entropy", title="Uncertainty for Incorrect Predictions")
