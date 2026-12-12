"""Future paired MRI-CT multimodal scaffold.

This module is intentionally honest: it is a ready-to-extend scaffold and is not
used by default because the current dataset is not paired by subject.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.classifier import BinaryClassifier


class DualEncoderMultimodalScaffold(nn.Module):
    """Dual encoder scaffold for future paired MRI-CT fusion."""

    def __init__(self, mri_cfg: dict, ct_cfg: dict, projection_dim: int = 256, fusion: str = "concat") -> None:
        super().__init__()
        self.mri_encoder = BinaryClassifier(**mri_cfg)
        self.ct_encoder = BinaryClassifier(**ct_cfg)
        self.mri_projection = nn.Linear(self.mri_encoder.feature_dim, projection_dim)
        self.ct_projection = nn.Linear(self.ct_encoder.feature_dim, projection_dim)
        self.fusion = fusion
        fused_dim = projection_dim * 2 if fusion == "concat" else projection_dim
        self.classifier = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(fused_dim, 1),
        )

    def forward(self, mri: torch.Tensor, ct: torch.Tensor) -> torch.Tensor:
        mri_features = self.mri_projection(self.mri_encoder.forward_features(mri))
        ct_features = self.ct_projection(self.ct_encoder.forward_features(ct))
        if self.fusion == "concat":
            fused = torch.cat([mri_features, ct_features], dim=1)
        elif self.fusion == "weighted_sum":
            fused = 0.5 * (mri_features + ct_features)
        else:
            raise ValueError(f"Unsupported fusion strategy: {self.fusion}")
        return self.classifier(fused).squeeze(1)
