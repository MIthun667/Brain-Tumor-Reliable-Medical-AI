"""Matplotlib plotting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.io import ensure_dir

plt.rcParams.update({"figure.dpi": 140, "savefig.bbox": "tight", "font.size": 10})


def _save(fig, path: str | Path, also_pdf: bool = True) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path)
    if also_pdf:
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_training_curves(log_df: pd.DataFrame, out_dir: str | Path, also_pdf: bool = True) -> None:
    out_dir = ensure_dir(out_dir)
    for column in ["train_loss", "val_loss", "val_auroc", "val_f1"]:
        if column not in log_df:
            continue
    fig, ax = plt.subplots(figsize=(6, 4))
    if "train_loss" in log_df:
        ax.plot(log_df["epoch"], log_df["train_loss"], label="Train Loss")
    if "val_loss" in log_df:
        ax.plot(log_df["epoch"], log_df["val_loss"], label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    _save(fig, out_dir / "training_loss_curve.png", also_pdf=also_pdf)

    fig, ax = plt.subplots(figsize=(6, 4))
    if "val_auroc" in log_df:
        ax.plot(log_df["epoch"], log_df["val_auroc"], label="Val AUROC")
    if "val_f1" in log_df:
        ax.plot(log_df["epoch"], log_df["val_f1"], label="Val F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.legend()
    _save(fig, out_dir / "validation_metric_curves.png", also_pdf=also_pdf)


def plot_curve(df: pd.DataFrame, x: str, y: str, path: str | Path, xlabel: str, ylabel: str, title: Optional[str] = None, also_pdf: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(df[x], df[y], linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    _save(fig, path, also_pdf=also_pdf)


def plot_confusion_matrix(cm_df: pd.DataFrame, path: str | Path, title: str, also_pdf: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm_df.values, cmap="Blues")
    ax.set_xticks(range(len(cm_df.columns)), labels=cm_df.columns)
    ax.set_yticks(range(len(cm_df.index)), labels=cm_df.index)
    for i in range(cm_df.shape[0]):
        for j in range(cm_df.shape[1]):
            ax.text(j, i, f"{cm_df.iloc[i, j]:.2f}" if isinstance(cm_df.iloc[i, j], float) else str(cm_df.iloc[i, j]), ha="center", va="center")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    _save(fig, path, also_pdf=also_pdf)


def plot_histogram(values: Iterable[float], path: str | Path, xlabel: str, ylabel: str = "Count", title: Optional[str] = None, bins: int = 20, also_pdf: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(list(values), bins=bins, color="#4c78a8", edgecolor="black", alpha=0.85)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    _save(fig, path, also_pdf=also_pdf)


def plot_scatter(x: np.ndarray, y: np.ndarray, labels: Iterable, path: str | Path, xlabel: str = "Dim 1", ylabel: str = "Dim 2", also_pdf: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = np.asarray(list(labels))
    unique = np.unique(labels)
    cmap = plt.cm.get_cmap("tab10", len(unique))
    for idx, label in enumerate(unique):
        mask = labels == label
        ax.scatter(x[mask], y[mask], s=18, alpha=0.7, label=str(label), color=cmap(idx))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    _save(fig, path, also_pdf=also_pdf)


def plot_bar(labels: Iterable[str], values: Iterable[float], path: str | Path, ylabel: str, title: str, also_pdf: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(labels), list(values), color="#72b7b2", edgecolor="black")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _save(fig, path, also_pdf=also_pdf)
