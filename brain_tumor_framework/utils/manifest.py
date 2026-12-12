"""Manifest and dataset statistics helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image

from data.scan_dataset import build_manifest
from utils.io import ensure_dir, save_csv, save_json


def create_and_save_manifest(data_root: str | Path, manifest_path: str | Path, extensions) -> pd.DataFrame:
    manifest = build_manifest(data_root, extensions=extensions)
    save_csv(manifest, manifest_path)
    return manifest


def compute_dataset_stats(manifest: pd.DataFrame, max_samples: int = 512) -> Dict[str, list]:
    sample_df = manifest.sample(n=min(max_samples, len(manifest)), random_state=1)
    means = []
    stds = []
    for _, row in sample_df.iterrows():
        image = Image.open(row["filepath"]).convert("L").convert("RGB")
        arr = np.asarray(image, dtype=np.float32) / 255.0
        means.append(arr.mean(axis=(0, 1)))
        stds.append(arr.std(axis=(0, 1)))
    mean = np.stack(means).mean(axis=0).tolist()
    std = np.stack(stds).mean(axis=0).tolist()
    return {"mean": mean, "std": std}
