"""CLI script for auditing manifest and generating splits."""

import argparse
import logging
import json
import sys
from pathlib import Path
import yaml
import pandas as pd

# Add the project root (brain_tumor_framework/) to PYTHONPATH
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.scan_dataset import build_manifest, audit_manifest
from data.split import generate_splits, audit_splits, save_split_reports

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def find_data_root() -> Path:
    """Search for the data root by looking for the dataset directories."""
    cwd = Path.cwd()
    # Check current directory and up to 4 levels of parents
    for path in [cwd] + list(cwd.parents)[:4]:
        if (path / "Brain Tumor MRI images").exists() or (path / "Brain Tumor CT scan Images").exists():
            return path
    return cwd

def main():
    parser = argparse.ArgumentParser(description="Audit data and generate splits.")
    parser.add_argument("--config", type=str, required=True, help="Path to default.yaml")
    parser.add_argument("--data-root", type=str, default=None, help="Path to raw dataset (auto-detected if omitted)")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    args = parser.parse_args()

    # Auto-detect data root if not provided
    data_root = Path(args.data_root) if args.data_root else find_data_root()
    logger.info(f"Using data root: {data_root.resolve()}")

    config = load_config(args.config)
    data_cfg = config["data"]
    
    # 1. Build & Audit Manifest
    logger.info("Building manifest...")
    manifest = build_manifest(
        data_root=data_root,
        group_strategy=data_cfg.get("group_strategy", "auto")
    )
    
    # Define paths relative to the project root (brain_tumor_framework/)
    project_root = Path(__file__).resolve().parents[1]
    output_base = project_root / args.output_dir
    
    audit_dir = output_base / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_audit = audit_manifest(manifest)
    with open(audit_dir / "manifest_audit.json", "w") as f:
        json.dump(manifest_audit, f, indent=2)
    logger.info(f"Manifest audit saved to {audit_dir / 'manifest_audit.json'}")

    manifest_path = output_base / "manifests" / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    logger.info(f"Manifest CSV saved to {manifest_path}")

    # 2. Generate splits for multiple seeds
    split_dir = output_base / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    
    seeds = config["training"].get("seeds", [1, 2, 3, 4, 5])
    
    for seed in seeds:
        logger.info(f"Generating splits for seed {seed}...")
        train_df, val_df, test_df = generate_splits(
            manifest,
            train_ratio=data_cfg["train_ratio"],
            val_ratio=data_cfg["val_ratio"],
            test_ratio=data_cfg["test_ratio"],
            seed=seed,
            group_col="group_id"
        )
        
        # Audit Split
        split_audit = audit_splits(train_df, val_df, test_df, group_col="group_id")
        save_split_reports(split_audit, audit_dir, seed)
        
        # Combine and Save
        full_df = pd.concat([train_df, val_df, test_df])
        split_save_path = split_dir / f"split_seed_{seed}.csv"
        full_df.to_csv(split_save_path, index=False)
        logger.info(f"Split CSV for seed {seed} saved to {split_save_path}")

if __name__ == "__main__":
    main()
