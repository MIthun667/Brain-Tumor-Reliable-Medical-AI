"""Scheduler builders."""

from __future__ import annotations

import torch.optim.lr_scheduler as lr_scheduler


def build_scheduler(optimizer, config: dict):
    training_cfg = config["training"]
    scheduler_name = training_cfg["scheduler"]
    if scheduler_name == "cosine":
        return lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=training_cfg["epochs"],
            eta_min=training_cfg["min_lr"],
        )
    if scheduler_name == "plateau":
        return lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    if scheduler_name == "none":
        return None
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")
