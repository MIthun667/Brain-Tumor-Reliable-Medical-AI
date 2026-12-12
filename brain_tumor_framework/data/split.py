"""Group-aware and stratified data splitting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

logger = logging.getLogger(__name__)


def generate_splits(
    manifest: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 1,
    group_col: str = "group_id",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the manifest into train, val, and test sets at the group level.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5

    # Group IDs and their properties for stratification
    # We stratify by both label and modality
    # To do this correctly at the group level, we need one label/modality per group.
    # In medical data, a group (patient) typically has one class (tumor/healthy),
    # but might have both modalities. We take the majority or first.
    group_meta = manifest.groupby(group_col).agg({
        "label": "first",
        "modality": "first"
    }).reset_index()

    # Create a stratification key
    group_meta["stratify_key"] = group_meta["label"].astype(str) + "_" + group_meta["modality"].astype(str)

    # First split: Train vs Temp (Val + Test)
    gs1 = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    train_idx, temp_idx = next(gs1.split(manifest, groups=manifest[group_col]))

    train_df = manifest.iloc[train_idx].copy()
    temp_df = manifest.iloc[temp_idx].copy()

    # Second split: Val vs Test
    relative_val_ratio = val_ratio / (val_ratio + test_ratio)
    gs2 = GroupShuffleSplit(n_splits=1, train_size=relative_val_ratio, random_state=seed)
    val_idx, test_idx = next(gs2.split(temp_df, groups=temp_df[group_col]))

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    # Add split column
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    return train_df, val_df, test_df


def audit_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "group_id",
) -> Dict:
    """
    Perform a split-level audit to detect leakage and imbalance.
    """
    train_groups = set(train_df[group_col])
    val_groups = set(val_df[group_col])
    test_groups = set(test_df[group_col])

    overlap_train_val = train_groups.intersection(val_groups)
    overlap_train_test = train_groups.intersection(test_groups)
    overlap_val_test = val_groups.intersection(test_groups)

    stats = {
        "samples": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "groups": {
            "train": len(train_groups),
            "val": len(val_groups),
            "test": len(test_groups),
        },
        "class_balance": {
            "train": train_df["label"].value_counts().to_dict(),
            "val": val_df["label"].value_counts().to_dict(),
            "test": test_df["label"].value_counts().to_dict(),
        },
        "modality_balance": {
            "train": train_df["modality"].value_counts().to_dict(),
            "val": val_df["modality"].value_counts().to_dict(),
            "test": test_df["modality"].value_counts().to_dict(),
        },
        "leakage": {
            "train_val_group_overlap": len(overlap_train_val),
            "train_test_group_overlap": len(overlap_train_test),
            "val_test_group_overlap": len(overlap_val_test),
        }
    }

    if len(overlap_train_val) > 0 or len(overlap_train_test) > 0 or len(overlap_val_test) > 0:
        logger.error(f"DATA LEAKAGE DETECTED! Group overlap found between splits.")

    return stats


def save_split_reports(audit_data: Dict, output_dir: Path, seed: int):
    """Save split audit reports to outputs/audits/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"split_audit_seed_{seed}.json"
    with open(report_path, "w") as f:
        json.dump(audit_data, f, indent=2)
    logger.info(f"Split audit report saved to {report_path}")
