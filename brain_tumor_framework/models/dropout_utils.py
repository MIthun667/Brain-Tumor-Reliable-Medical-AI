"""Dropout helpers for MC Dropout inference."""

from __future__ import annotations

import torch.nn as nn


def enable_dropout(model: nn.Module) -> None:
    """Enable dropout layers during evaluation for MC Dropout."""
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()
