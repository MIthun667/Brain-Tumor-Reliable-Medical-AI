"""Loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=self.pos_weight)
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        return ((1 - pt) ** self.gamma * bce).mean()


def build_loss(config: dict, pos_weight: float | None = None, device: str = "cpu") -> nn.Module:
    criterion_name = config["training"]["criterion"]
    pos_weight_tensor = None if pos_weight is None else torch.tensor([pos_weight], dtype=torch.float32, device=device)
    if criterion_name == "bce":
        return nn.BCEWithLogitsLoss()
    if criterion_name == "weighted_bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    if criterion_name == "focal":
        return FocalLoss(gamma=config["training"]["focal_gamma"], pos_weight=pos_weight_tensor)
    raise ValueError(f"Unsupported criterion: {criterion_name}")
