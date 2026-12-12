"""Optimizer builders."""

from __future__ import annotations

import torch.optim as optim


def build_optimizer(model, config: dict):
    training_cfg = config["training"]
    params = [p for p in model.parameters() if p.requires_grad]
    if training_cfg["optimizer"] == "adamw":
        return optim.AdamW(params, lr=training_cfg["lr"], weight_decay=training_cfg["weight_decay"])
    if training_cfg["optimizer"] == "sgd":
        return optim.SGD(params, lr=training_cfg["lr"], momentum=0.9, weight_decay=training_cfg["weight_decay"])
    raise ValueError(f"Unsupported optimizer: {training_cfg['optimizer']}")
