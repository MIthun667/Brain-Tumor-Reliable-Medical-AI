#!/usr/bin/env python
"""Checkpoint evaluation entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.dataset import BrainTumorDataset
from data.transforms import build_transforms
from models.classifier import BinaryClassifier
from training.engine import evaluate_model
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.io import load_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--modality", default="combined", choices=["combined", "MRI", "CT"])
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    device = torch.device(config["training"]["device"] if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    model = BinaryClassifier(**checkpoint["config"]["model"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    split_path = Path(config["data"]["split_dir"]) / f"splits_{args.modality}_seed_{config['training']['seed']}.csv"
    split_df = pd.read_csv(split_path)
    stats = load_json(config["data"]["computed_stats_path"]) if config["data"]["normalization"] == "dataset" else None
    _, eval_tfm = build_transforms(config, stats)
    dataset = BrainTumorDataset(split_df[split_df["split"] == args.split], transform=eval_tfm)
    loader = DataLoader(dataset, batch_size=config["data"]["batch_size"], shuffle=False, num_workers=config["data"]["num_workers"])
    evaluate_model(
        model,
        loader,
        device=device,
        out_dir=Path(args.checkpoint).resolve().parent.parent,
        split_name=args.split,
        threshold_mode=config["evaluation"]["threshold_selection"],
        threshold_metric=config["evaluation"]["threshold_metric"],
        fixed_threshold=0.5,
        num_bins=config["evaluation"]["num_calibration_bins"],
        selective_steps=config["evaluation"]["selective_prediction_steps"],
        mc_dropout_enabled=config["evaluation"]["mc_dropout_enabled"],
        mc_dropout_passes=config["evaluation"]["mc_dropout_passes"],
        save_per_pass_probs=config["evaluation"]["save_per_pass_probs"],
    )


if __name__ == "__main__":
    main()
