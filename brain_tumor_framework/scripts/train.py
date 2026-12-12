"""Core training script for the Brain Tumor Framework."""

import argparse
import logging
import sys
from pathlib import Path
import yaml
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.dataset import BrainTumorDataset
from data.transforms import get_transforms, get_inference_transforms
from models.classifier import BinaryClassifier
from training.trainer import Trainer
from evaluation.metrics import compute_binary_metrics, optimize_threshold

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_config(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Handle inheritance if present
    if "inherits" in config:
        base_path = Path(config_path).parent / config["inherits"]
        with open(base_path, "r") as f:
            base_config = yaml.safe_load(f)
        # Deep merge (simple version for this depth)
        for key, value in config.items():
            if isinstance(value, dict) and key in base_config:
                base_config[key].update(value)
            else:
                base_config[key] = value
        return base_config
    return config

def main():
    parser = argparse.ArgumentParser(description="Train brain tumor classifier.")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--experiment-name", type=str, default=None, help="Override experiment name")
    parser.add_argument("--modality", type=str, default=None, help="Override modality")
    args = parser.parse_args()

    config = load_config(args.config)
    
    # Overrides
    if args.seed: config["training"]["seed"] = args.seed
    if args.experiment_name: config["experiment"]["name"] = args.experiment_name
    if args.modality: config["data"]["modality"] = args.modality

    seed = config["training"]["seed"]
    torch.manual_seed(seed)
    
    # 1. Load Data
    split_path = Path(config["data"]["split_dir"]) / f"split_seed_{seed}.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found for seed {seed} at {split_path}. Run make_splits.py first.")
    
    df = pd.read_csv(split_path)
    
    # Filter by modality if not combined
    modality = config["data"]["modality"]
    if modality != "combined":
        df = df[df["modality"] == modality].copy()
        logger.info(f"Filtered to {modality} only: {len(df)} samples.")

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    # 2. Setup Transforms & Loaders
    train_tfm = get_transforms(
        profile=config["augmentation"]["profile"],
        image_size=config["data"]["image_size"],
        normalization=config["data"]["normalization"]
    )
    eval_tfm = get_inference_transforms(
        image_size=config["data"]["image_size"],
        normalization=config["data"]["normalization"]
    )

    train_loader = DataLoader(
        BrainTumorDataset(train_df, transform=train_tfm),
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        pin_memory=config["data"]["pin_memory"]
    )
    val_loader = DataLoader(
        BrainTumorDataset(val_df, transform=eval_tfm),
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"]
    )
    test_loader = DataLoader(
        BrainTumorDataset(test_df, transform=eval_tfm),
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"]
    )

    # 3. Build Model
    model = BinaryClassifier(**config["model"])
    
    # 4. Setup Training
    device = config["training"]["device"] if torch.cuda.is_available() else "cpu"
    
    # Criterion
    if config["training"]["criterion"] == "weighted_bce":
        pos_count = train_df["label"].sum()
        neg_count = len(train_df) - pos_count
        pos_weight = torch.tensor([neg_count / max(pos_count, 1)]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    if config["training"]["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["training"]["epochs"])
    else:
        scheduler = None

    output_dir = Path(config["experiment"]["output_root"]) / config["experiment"]["name"] / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 5. Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=output_dir,
        monitor=config["training"]["monitor"],
        patience=config["training"]["early_stopping_patience"],
        mixed_precision=config["training"]["mixed_precision"]
    )

    logger.info(f"Starting training for {config['experiment']['name']} Seed {seed}...")
    trainer.train(num_epochs=config["training"]["epochs"])

    # 6. Final Test Evaluation
    logger.info("Training complete. Evaluating on test set...")
    model.load_state_dict(torch.load(output_dir / "checkpoints" / "best.pt"))
    model.eval()
    
    # Collect val predictions for threshold optimization if needed
    val_logits, val_labels = [], []
    with torch.no_grad():
        for images, labels, _ in val_loader:
            logits = model(images.to(device))
            val_logits.append(logits.cpu())
            val_labels.append(labels)
    val_logits = torch.cat(val_logits).numpy()
    val_labels = torch.cat(val_labels).numpy()

    if config["evaluation"]["threshold_selection"] == "val_optimized":
        threshold = optimize_threshold(val_labels, val_logits, metric=config["evaluation"]["threshold_metric"])
        logger.info(f"Optimized threshold found: {threshold:.4f}")
    else:
        threshold = 0.5

    # Test Eval
    test_logits, test_labels, test_metadata = [], [], []
    with torch.no_grad():
        for images, labels, metadata in test_loader:
            logits = model(images.to(device))
            test_logits.append(logits.cpu())
            test_labels.append(labels)
            test_metadata.append(metadata)

    test_logits = torch.cat(test_logits).numpy()
    test_labels = torch.cat(test_labels).numpy()
    
    test_metrics = compute_binary_metrics(test_labels, test_logits, threshold=threshold)
    test_metrics["threshold"] = threshold
    
    # Save metrics
    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    pd.DataFrame([test_metrics]).to_csv(output_dir / "test_metrics.csv", index=False)
    
    # Save per-sample predictions
    y_prob = 1.0 / (1.0 + __import__("numpy").exp(-test_logits))
    pred_df = pd.DataFrame({
        "filename": [m["filename"][i] for m in test_metadata for i in range(len(m["filename"]))],
        "modality": [m["modality"][i] for m in test_metadata for i in range(len(m["modality"]))],
        "label": test_labels,
        "logit": test_logits,
        "probability": y_prob,
        "prediction": (y_prob >= threshold).astype(int)
    })
    pred_df.to_csv(output_dir / "per_sample_predictions.csv", index=False)

    logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}, F1: {test_metrics['f1']:.4f}")

if __name__ == "__main__":
    import json
    main()
