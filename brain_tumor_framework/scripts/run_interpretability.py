#!/usr/bin/env python
"""Generate interpretability outputs for a checkpoint."""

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
from interpretability.embeddings import run_embeddings
from interpretability.error_analysis import run_error_analysis
from interpretability.gradcam import run_gradcam
from interpretability.integrated_gradients import run_integrated_gradients
from interpretability.occlusion import run_occlusion
from interpretability.saliency import run_saliency
from models.classifier import BinaryClassifier
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.io import load_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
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
    test_df = split_df[split_df["split"] == "test"].copy()
    loader = DataLoader(BrainTumorDataset(test_df, transform=eval_tfm), batch_size=config["data"]["batch_size"], shuffle=False, num_workers=config["data"]["num_workers"])
    out_dir = Path(args.checkpoint).resolve().parent.parent / "interpretability"
    run_gradcam(model, loader, device, out_dir / "gradcam", max_samples=config["interpretability"]["sample_count"])
    run_saliency(model, loader, device, out_dir / "saliency", max_samples=config["interpretability"]["sample_count"])
    run_integrated_gradients(model, loader, device, out_dir / "integrated_gradients", max_samples=config["interpretability"]["sample_count"])
    run_occlusion(model, loader, device, out_dir / "occlusion", patch_size=config["interpretability"]["occlusion_patch_size"], max_samples=config["interpretability"]["sample_count"])
    run_embeddings(model, loader, device, out_dir / "embeddings", method=config["interpretability"]["embedding_method"], max_samples=config["interpretability"]["embedding_max_samples"])
    pred_csv = Path(args.checkpoint).resolve().parent.parent / "per_sample_predictions.csv"
    if pred_csv.exists():
        run_error_analysis(pd.read_csv(pred_csv), out_dir / "error_analysis", top_k=config["evaluation"]["error_top_k"])


if __name__ == "__main__":
    main()
