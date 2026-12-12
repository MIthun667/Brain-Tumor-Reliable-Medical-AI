"""Modular binary classifier with multiple head versions and backbone dropout support."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.backbones import build_timm_backbone, build_torchvision_backbone, inject_dropout


class BinaryClassifier(nn.Module):
    """
    Experimental classifier supporting backbone dropout, modular heads, and grayscale adaptation.
    """

    def __init__(
        self,
        name: str,
        source: str = "torchvision",
        pretrained: bool = True,
        head_type: str = "mlp_v1",
        hidden_dim: int = 512,
        dropout_rate_head: float = 0.3,
        dropout_rate_backbone: float = 0.0,
        in_channels: int = 3,
        **kwargs,
    ) -> None:
        super().__init__()

        # 1. Build Backbone
        if source == "torchvision":
            self.backbone, in_features = build_torchvision_backbone(
                name, pretrained=pretrained, in_channels=in_channels
            )
        elif source == "timm":
            self.backbone, in_features = build_timm_backbone(
                name, pretrained=pretrained, in_channels=in_channels
            )
        else:
            raise ValueError(f"Unsupported model source: {source}")

        self.feature_dim = in_features

        # 2. Inject Backbone Dropout (if requested)
        if dropout_rate_backbone > 0:
            inject_dropout(self.backbone, dropout_rate_backbone)

        # 3. Build Modular Head
        if head_type == "mlp_v1":
            # Simple traditional head
            self.head = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate_head),
                nn.Linear(hidden_dim, 1),
            )
        elif head_type == "mlp_v2":
            # Publication-grade head with BatchNorm and multiple layers
            self.head = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate_head),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate_head),
                nn.Linear(hidden_dim // 2, 1),
            )
        else:
            raise ValueError(f"Unsupported head_type: {head_type}")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.head(features).squeeze(1)
