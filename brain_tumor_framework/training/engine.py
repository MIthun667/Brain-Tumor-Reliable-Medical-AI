"""Training and inference engine."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.calibration import TemperatureScaler, compute_calibration_metrics, reliability_bins
from evaluation.metrics import compute_confusion, compute_metrics, find_best_threshold, roc_pr_curves
from evaluation.selective_prediction import retained_metrics_curve, risk_coverage_curve, summarize_selective_prediction
from models.dropout_utils import enable_dropout
from utils.checkpoint import save_checkpoint
from utils.io import ensure_dir, save_csv, save_json, save_yaml
from utils.logger import CSVLogger
from utils.plotting import plot_confusion_matrix, plot_curve, plot_histogram, plot_training_curves
from training.early_stopping import EarlyStopping


def _to_device(batch: Dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    images = batch["image"].to(device, non_blocking=True)
    labels = batch["label"].to(device, dtype=torch.float32, non_blocking=True)
    return images, labels


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, mixed_precision=False, grad_clip_norm=None):
    model.train()
    running_loss = 0.0
    for batch in tqdm(loader, desc="train", leave=False):
        images, labels = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=mixed_precision):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        if grad_clip_norm:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device, mc_dropout_passes=0, save_per_pass_probs=False):
    model.eval()
    rows = []
    per_pass_probs = []
    for batch in tqdm(loader, desc="predict", leave=False):
        images, labels = _to_device(batch, device)
        logits = model(images)
        probs = torch.sigmoid(logits)
        probs_mean = probs
        variance = torch.zeros_like(probs)
        entropy = -(probs * torch.log(probs.clamp(1e-7, 1 - 1e-7)) + (1 - probs) * torch.log((1 - probs).clamp(1e-7, 1 - 1e-7)))
        mutual_information = torch.zeros_like(probs)
        if mc_dropout_passes and mc_dropout_passes > 1:
            enable_dropout(model)
            samples = []
            for _ in range(mc_dropout_passes):
                sample_probs = torch.sigmoid(model(images))
                samples.append(sample_probs.unsqueeze(0))
            stacked = torch.cat(samples, dim=0)
            probs_mean = stacked.mean(dim=0)
            variance = stacked.var(dim=0)
            entropy = -(probs_mean * torch.log(probs_mean.clamp(1e-7, 1 - 1e-7)) + (1 - probs_mean) * torch.log((1 - probs_mean).clamp(1e-7, 1 - 1e-7)))
            expected_entropy = (-(stacked * torch.log(stacked.clamp(1e-7, 1 - 1e-7)) + (1 - stacked) * torch.log((1 - stacked).clamp(1e-7, 1 - 1e-7)))).mean(dim=0)
            mutual_information = entropy - expected_entropy
            if save_per_pass_probs:
                per_pass_probs.extend(stacked.cpu().numpy().transpose(1, 0).tolist())
        confidence = torch.maximum(probs_mean, 1 - probs_mean)
        for idx in range(images.size(0)):
            rows.append(
                {
                    "filepath": batch["filepath"][idx],
                    "filename": batch["filename"][idx],
                    "modality": batch["modality"][idx],
                    "true_label": int(labels[idx].item()),
                    "logit": float(logits[idx].item()),
                    "prob_tumor": float(probs_mean[idx].item()),
                    "prob_healthy": float(1.0 - probs_mean[idx].item()),
                    "confidence": float(confidence[idx].item()),
                    "uncertainty_entropy": float(entropy[idx].item()),
                    "uncertainty_variance": float(variance[idx].item()),
                    "mutual_information": float(mutual_information[idx].item()),
                    "split": batch["split"][idx],
                }
            )
    pred_df = pd.DataFrame(rows)
    return pred_df, per_pass_probs


def evaluate_predictions(pred_df: pd.DataFrame, threshold: float, num_bins: int, selective_steps: int) -> Dict:
    y_true = pred_df["true_label"].to_numpy()
    probs = pred_df["prob_tumor"].to_numpy()
    metrics = compute_metrics(y_true, probs, threshold=threshold)
    cm_df, norm_cm_df = compute_confusion(y_true, probs, threshold)
    roc_df, pr_df = roc_pr_curves(y_true, probs)
    calib_df = reliability_bins(y_true, probs, num_bins=num_bins)
    calibration_metrics = compute_calibration_metrics(y_true, probs, num_bins=num_bins)

    pred_df = pred_df.copy()
    pred_df["pred_label"] = (pred_df["prob_tumor"] >= threshold).astype(int)
    pred_df["correctness"] = (pred_df["pred_label"] == pred_df["true_label"]).astype(int)
    risk_df = risk_coverage_curve(pred_df["correctness"].to_numpy(), pred_df["confidence"].to_numpy(), steps=selective_steps)
    retained_df = retained_metrics_curve(
        pred_df["true_label"].to_numpy(),
        pred_df["pred_label"].to_numpy(),
        pred_df["confidence"].to_numpy(),
        steps=selective_steps,
    )
    selective_metrics = summarize_selective_prediction(risk_df)
    return {
        "metrics": {**metrics, **calibration_metrics, **selective_metrics, "threshold": float(threshold)},
        "pred_df": pred_df,
        "confusion": cm_df,
        "norm_confusion": norm_cm_df,
        "roc": roc_df,
        "pr": pr_df,
        "calibration": calib_df,
        "risk_coverage": risk_df,
        "retained": retained_df,
    }


def evaluate_model(
    model,
    loader,
    device,
    out_dir: str | Path,
    split_name: str,
    threshold_mode: str = "fixed",
    threshold_metric: str = "f1",
    fixed_threshold: float = 0.5,
    num_bins: int = 15,
    selective_steps: int = 100,
    mc_dropout_enabled: bool = False,
    mc_dropout_passes: int = 30,
    save_per_pass_probs: bool = False,
    reference_val_df: pd.DataFrame | None = None,
):
    out_dir = ensure_dir(out_dir)
    pred_df, per_pass = predict(
        model,
        loader,
        device=device,
        mc_dropout_passes=mc_dropout_passes if mc_dropout_enabled else 0,
        save_per_pass_probs=save_per_pass_probs,
    )
    threshold = fixed_threshold
    if threshold_mode == "val_optimized" and reference_val_df is not None:
        threshold = find_best_threshold(reference_val_df["true_label"].to_numpy(), reference_val_df["prob_tumor"].to_numpy(), metric=threshold_metric)["threshold"]
    results = evaluate_predictions(pred_df, threshold, num_bins, selective_steps)
    save_json(results["metrics"], out_dir / f"{split_name}_metrics.json")
    save_csv(results["pred_df"], out_dir / f"{split_name}_per_sample_predictions.csv")
    save_csv(results["calibration"], out_dir / f"{split_name}_calibration.csv")
    save_csv(results["confusion"].reset_index(names="true_label"), out_dir / f"{split_name}_confusion_matrix.csv")
    save_csv(results["norm_confusion"].reset_index(names="true_label"), out_dir / f"{split_name}_normalized_confusion_matrix.csv")
    save_csv(results["roc"], out_dir / f"{split_name}_roc_curve.csv")
    save_csv(results["pr"], out_dir / f"{split_name}_pr_curve.csv")
    save_csv(results["risk_coverage"], out_dir / f"{split_name}_risk_coverage.csv")
    save_csv(results["retained"], out_dir / f"{split_name}_retained_metrics.csv")
    if per_pass:
        save_json({"per_pass_probabilities": per_pass}, out_dir / f"{split_name}_mc_pass_probabilities.json")

    figures_dir = ensure_dir(out_dir / "figures")
    plot_confusion_matrix(results["confusion"], figures_dir / f"{split_name}_confusion_matrix.png", title=f"{split_name} Confusion Matrix")
    plot_confusion_matrix(results["norm_confusion"], figures_dir / f"{split_name}_normalized_confusion_matrix.png", title=f"{split_name} Normalized Confusion Matrix")
    plot_curve(results["roc"], "fpr", "tpr", figures_dir / f"{split_name}_roc_curve.png", "False Positive Rate", "True Positive Rate", title=f"{split_name} ROC")
    plot_curve(results["pr"], "recall", "precision", figures_dir / f"{split_name}_pr_curve.png", "Recall", "Precision", title=f"{split_name} PR")
    plot_curve(results["risk_coverage"], "coverage", "risk", figures_dir / f"{split_name}_risk_coverage.png", "Coverage", "Risk", title=f"{split_name} Risk-Coverage")
    plot_curve(results["retained"], "coverage", "retained_accuracy", figures_dir / f"{split_name}_retained_accuracy.png", "Coverage", "Retained Accuracy", title=f"{split_name} Retained Accuracy")
    plot_curve(results["retained"], "coverage", "retained_f1", figures_dir / f"{split_name}_retained_f1.png", "Coverage", "Retained F1", title=f"{split_name} Retained F1")
    plot_histogram(results["pred_df"]["confidence"], figures_dir / f"{split_name}_confidence_histogram.png", xlabel="Confidence", title=f"{split_name} Confidence")
    plot_histogram(results["pred_df"]["uncertainty_entropy"], figures_dir / f"{split_name}_uncertainty_histogram.png", xlabel="Predictive Entropy", title=f"{split_name} Uncertainty")
    return results


def fit_temperature_scaler(val_df: pd.DataFrame) -> TemperatureScaler:
    scaler = TemperatureScaler().fit(val_df["logit"].to_numpy(), val_df["true_label"].to_numpy())
    return scaler


def train_model(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer,
    scheduler,
    criterion,
    config: Dict,
    device: torch.device,
    out_dir: str | Path,
):
    out_dir = ensure_dir(out_dir)
    checkpoints_dir = ensure_dir(Path(out_dir) / "checkpoints")
    save_yaml(config, Path(out_dir) / "config.yaml")
    logger = CSVLogger(Path(out_dir) / "train_log.csv")
    scaler = GradScaler(device.type, enabled=config["training"]["mixed_precision"] and device.type == "cuda")
    stopper = EarlyStopping(
        patience=config["training"]["early_stopping_patience"],
        mode=config["training"]["monitor_mode"],
    )
    best_val = None
    for epoch in range(config["training"]["epochs"]):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler,
            mixed_precision=config["training"]["mixed_precision"] and device.type == "cuda",
            grad_clip_norm=config["training"]["grad_clip_norm"],
        )
        val_pred_df, _ = predict(model, val_loader, device)
        threshold = 0.5
        val_results = evaluate_predictions(
            val_pred_df,
            threshold=threshold,
            num_bins=config["evaluation"]["num_calibration_bins"],
            selective_steps=config["evaluation"]["selective_prediction_steps"],
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_results["metrics"]["nll"],
            "val_accuracy": val_results["metrics"]["accuracy"],
            "val_precision": val_results["metrics"]["precision"],
            "val_recall": val_results["metrics"]["recall"],
            "val_specificity": val_results["metrics"]["specificity"],
            "val_f1": val_results["metrics"]["f1"],
            "val_auroc": val_results["metrics"]["auroc"],
            "val_auprc": val_results["metrics"]["auprc"],
            "val_balanced_accuracy": val_results["metrics"]["balanced_accuracy"],
            "val_mcc": val_results["metrics"]["mcc"],
        }
        logger.log(row)
        monitor_key = f"val_{config['training']['monitor']}"
        improved = stopper.step(row[monitor_key])
        checkpoint_state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "config": config,
        }
        save_checkpoint(checkpoint_state, checkpoints_dir / "last.pt")
        if improved:
            best_val = val_results
            save_checkpoint(checkpoint_state, checkpoints_dir / "best.pt")
            save_json(val_results["metrics"], Path(out_dir) / "val_metrics.json")
        if scheduler is not None:
            if config["training"]["scheduler"] == "plateau":
                scheduler.step(row[monitor_key])
            else:
                scheduler.step()
        if stopper.should_stop:
            break

    log_df = pd.read_csv(Path(out_dir) / "train_log.csv")
    plot_training_curves(log_df, Path(out_dir) / "figures")
    return best_val
