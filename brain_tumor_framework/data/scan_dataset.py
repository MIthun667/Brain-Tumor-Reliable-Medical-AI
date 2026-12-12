"""Dataset scanning and manifest building utilities."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

logger = logging.getLogger(__name__)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LABEL_MAP = {"Healthy": 0, "Tumor": 1}
SOURCE_MAP = {
    "Brain Tumor MRI images": "MRI",
    "Brain Tumor CT scan Images": "CT",
}


def infer_group_id(filepath: Path, strategy: str = "auto") -> str:
    """
    Infer a patient or group identifier from a file path using different strategies.
    """
    stem = filepath.stem
    generic_names = {"tumor", "healthy", "brain", "mri", "ct", "image"}

    if strategy == "image_unique":
        return str(filepath.resolve())

    if strategy == "parent_dir":
        return filepath.parent.name

    # Regex for common patterns like "patient123", "sub-01", "ct_healthy (10)"
    filename_id_match = re.match(r"([a-zA-Z0-9_\-]+)", stem)
    filename_id = filename_id_match.group(1).strip("_").lower() if filename_id_match else stem.lower()

    # If the inferred ID is just a generic category name, it's not a subject ID.
    # Fallback to unique image if auto or filename strategy is used.
    if filename_id in generic_names or any(g in filename_id for g in ["healthy", "tumor"]):
        if strategy == "auto" or strategy == "filename":
            return str(filepath.resolve())

    if strategy == "filename":
        return filename_id

    # Auto strategy
    if filepath.parent.name in LABEL_MAP or filepath.parent.name.lower() in generic_names:
        return str(filepath.resolve())
    else:
        return filepath.parent.name


def build_manifest(
    data_root: str | Path,
    extensions: Iterable[str] = VALID_EXTENSIONS,
    group_strategy: str = "auto",
) -> pd.DataFrame:
    """
    Create the dataset manifest with robust group/patient identification.
    """
    data_root = Path(data_root)
    records: List[Dict[str, str | int]] = []

    for source_dir_name, modality in SOURCE_MAP.items():
        source_dir = data_root / source_dir_name
        if not source_dir.exists():
            logger.warning(f"Source directory not found: {source_dir}")
            continue

        for class_name, label in LABEL_MAP.items():
            class_dir = source_dir / class_name
            if not class_dir.exists():
                continue

            for filepath in class_dir.rglob("*"):
                if filepath.is_file() and filepath.suffix.lower() in extensions:
                    group_id = infer_group_id(filepath, strategy=group_strategy)
                    records.append(
                        {
                            "filepath": str(filepath.resolve()),
                            "filename": filepath.name,
                            "modality": modality,
                            "label": int(label),
                            "class_name": class_name,
                            "group_id": group_id,
                            "source_modality": modality,
                        }
                    )

    manifest = pd.DataFrame.from_records(records)
    if manifest.empty:
        raise FileNotFoundError(f"No supported images found under {data_root}")

    # Log grouping quality
    num_samples = len(manifest)
    num_groups = manifest["group_id"].nunique()
    avg_per_group = num_samples / num_groups
    logger.info(f"Manifest built: {num_samples} samples, {num_groups} unique groups. Avg {avg_per_group:.2f} samples/group.")

    if num_groups == num_samples and group_strategy != "image_unique":
        logger.warning("Each image has a unique group ID. True patient grouping might be missing.")

    return manifest


def audit_manifest(manifest: pd.DataFrame) -> Dict:
    """
    Perform a fairness and leakage audit on the manifest.
    """
    stats = {
        "total_samples": len(manifest),
        "class_distribution": manifest["label"].value_counts().to_dict(),
        "modality_distribution": manifest["modality"].value_counts().to_dict(),
        "unique_groups": manifest["group_id"].nunique(),
        "avg_samples_per_group": len(manifest) / manifest["group_id"].nunique(),
    }

    # Detect suspiciously large groups (potential leakage if generic names like 'tumor' are used as IDs)
    group_counts = manifest["group_id"].value_counts()
    suspicious_groups = group_counts[group_counts > group_counts.mean() + 3 * group_counts.std()]
    stats["suspicious_groups"] = suspicious_groups.to_dict()

    # Detect generic group names that might hide multiple patients
    generic_names = ["tumor", "healthy", "brain", "mri", "ct", "image"]
    generic_matches = group_counts[group_counts.index.str.lower().isin(generic_names)]
    stats["generic_group_matches"] = generic_matches.to_dict()

    return stats
