"""Uncertainty evaluation and selective prediction analysis script."""

import argparse
import logging
import json
import sys
from pathlib import Path
import yaml
import pandas as pd
import torch
from torch.utils.data import DataLoader
import numpy as np

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.dataset import BrainTumorDataset
from data.transforms import get_inference_transforms
from models.classifier import BinaryClassifier
from evaluation.metrics import compute_binary_metrics
from evaluation.calibration import compute_calibration_metrics, TemperatureScaler
from evaluation.selective_prediction import (
    compute_risk_coverage_curve,
    compute_aurc,
    compute_selective_metrics_at_coverages
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    if "inherits" in config:
        base_path = Path(config_path).parent / config["inherits"]
        with open(base_path, "r") as f:
            base_config = yaml.safe_load(f)
        for key, value in config.items():
            if isinstance(value, dict) and key in base_config:
                base_config[key].update(value)
            else:
                base_config[key] = value
        return base_config
    return config

@torch.no_grad()
def run_mc_dropout(model, loader, device, num_passes=30):
    model.train() # Keep dropout active
    all_probs = []
    all_labels = []
    
    for images, labels, _ in loader:
        images = images.to(device)
        pass_probs = []
        for _ in range(num_passes):
            logits = model(images)
            probs = 1.0 / (1.0 + torch.exp(-logits))
            pass_probs.append(probs.cpu().numpy())
        
        all_probs.append(np.stack(pass_probs, axis=1)) # [B, T]
        all_labels.append(labels.numpy())
        
    all_probs = np.concatenate(all_probs, axis=0) # [N, T]
    all_labels = np.concatenate(all_labels, axis=0) # [N]
    
    mean_prob = np.mean(all_probs, axis=1)
    variance = np.var(all_probs, axis=1)
    # Predictive entropy
    entropy = - (mean_prob * np.log(mean_prob + 1e-7) + (1 - mean_prob) * np.log(1 - mean_prob + 1e-7))
    
    return mean_prob, variance, entropy, all_labels

def main():
    parser = argparse.ArgumentParser(description="Evaluate uncertainty and selective prediction.")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    config = load_config(args.config)
    device = config["training"]["device"] if torch.cuda.is_available() else "cpu"
    
    # 1. Load Data
    split_path = Path(config["data"]["split_dir"]) / f"split_seed_{args.seed}.csv"
    df = pd.read_csv(split_path)
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    
    eval_tfm = get_inference_transforms(image_size=config["data"]["image_size"])
    val_loader = DataLoader(BrainTumorDataset(val_df, transform=eval_tfm), batch_size=config["data"]["batch_size"], shuffle=False)
    test_loader = DataLoader(BrainTumorDataset(test_df, transform=eval_tfm), batch_size=config["data"]["batch_size"], shuffle=False)

    # 2. Build Model
    model = BinaryClassifier(**config["model"])
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    
    # 3. Calibration (Temperature Scaling)
    if config["evaluation"]["calibration_method"] == "temperature":
        logger.info("Fitting temperature scaler on validation set...")
        model.eval()
        val_logits, val_labels = [], []
        with torch.no_grad():
            for images, labels, _ in val_loader:
                logits = model(images.to(device))
                val_logits.append(logits.cpu().numpy())
                val_labels.append(labels.numpy())
        val_logits = np.concatenate(val_logits)
        val_labels = np.concatenate(val_labels)
        
        scaler = TemperatureScaler().fit(val_logits, val_labels)
        logger.info(f"Optimal Temperature: {scaler.temperature:.4f}")
    else:
        scaler = None

    # 4. Uncertainty Estimation (MC Dropout)
    logger.info(f"Running MC Dropout with {config['evaluation']['mc_dropout_passes']} passes...")
    mean_prob, variance, entropy, test_labels = run_mc_dropout(
        model, test_loader, device, num_passes=config["evaluation"]["mc_dropout_passes"]
    )
    
    # Define confidence as 1 - entropy (normalized) or 1 - variance
    # Here we use 1 - variance as a simple confidence score for selective prediction
    confidence = 1.0 - variance
    
    # 5. Selective Prediction Analysis
    threshold = 0.5 # Default or from config
    preds = (mean_prob >= threshold).astype(int)
    correctness = (preds == test_labels).astype(int)
    
    rc_curve = compute_risk_coverage_curve(correctness, confidence)
    aurc = compute_aurc(rc_curve)
    selective_metrics = compute_selective_metrics_at_coverages(correctness, confidence)
    
    calibration_metrics = compute_calibration_metrics(test_labels, mean_prob)
    
    results = {
        "aurc": aurc,
        "ece": calibration_metrics["ece"],
        "mce": calibration_metrics["mce"],
        **selective_metrics
    }
    
    # 6. Save Results
    output_dir = Path(args.checkpoint).parent.parent
    with open(output_dir / "test_uncertainty_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    
    rc_curve.to_csv(output_dir / "risk_coverage_curve.csv", index=False)
    
    logger.info(f"Uncertainty Evaluation Complete. AURC: {aurc:.4f}, ECE: {results['ece']:.4f}")

if __name__ == "__main__":
    main()
