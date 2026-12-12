"""Core training loop with progress tracking and early stopping."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.metrics import compute_binary_metrics

logger = logging.getLogger(__name__)


class Trainer:
    """
    Handles training, validation, and checkpointing for binary classification.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = "cuda",
        output_dir: str | Path = "outputs",
        monitor: str = "f1",
        patience: int = 5,
        mixed_precision: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = Path(output_dir)
        self.monitor = monitor
        self.patience = patience
        self.mixed_precision = mixed_precision

        self.scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
        self.best_metric = -1.0 if monitor != "loss" else float("inf")
        self.patience_counter = 0

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        all_logits, all_labels = [], []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]", leave=False)
        for images, labels, _ in pbar:
            images, labels = images.to(self.device), labels.to(self.device, dtype=torch.float)
            self.optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.cpu())

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        all_logits = torch.cat(all_logits).numpy()
        all_labels = torch.cat(all_labels).numpy()
        metrics = compute_binary_metrics(all_labels, all_logits)
        metrics["loss"] = total_loss / len(self.train_loader)
        return metrics

    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_logits, all_labels = [], []

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]", leave=False)
        for images, labels, _ in pbar:
            images, labels = images.to(self.device), labels.to(self.device, dtype=torch.float)

            with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            total_loss += loss.item()
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

        all_logits = torch.cat(all_logits).numpy()
        all_labels = torch.cat(all_labels).numpy()
        metrics = compute_binary_metrics(all_labels, all_logits)
        metrics["loss"] = total_loss / len(self.val_loader)
        return metrics

    def train(self, num_epochs: int) -> Dict[str, Any]:
        """Runs the complete training loop."""
        history = []
        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, num_epochs + 1):
            train_metrics = self._train_epoch(epoch)
            val_metrics = self._val_epoch(epoch)

            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics[self.monitor])
                else:
                    self.scheduler.step()

            history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

            # Logging
            msg = (
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_metrics['loss']:.4f}, F1: {train_metrics['f1']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f}, F1: {val_metrics['f1']:.4f}"
            )
            logger.info(msg)

            # Checkpointing
            current_val_metric = val_metrics[self.monitor]
            is_best = (
                current_val_metric > self.best_metric
                if self.monitor != "loss"
                else current_val_metric < self.best_metric
            )

            if is_best:
                self.best_metric = current_val_metric
                self.patience_counter = 0
                torch.save(self.model.state_dict(), checkpoint_dir / "best.pt")
                logger.info(f"New best {self.monitor}: {self.best_metric:.4f}. Saved checkpoint.")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch}.")
                    break

            torch.save(self.model.state_dict(), checkpoint_dir / "last.pt")

        return history
