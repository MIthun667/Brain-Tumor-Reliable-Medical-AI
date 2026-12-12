"""Brain tumor dataset implementation for PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class BrainTumorDataset(Dataset):
    """
    Standard dataset for loading brain tumor images from a manifest.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[callable] = None,
        return_metadata: bool = True,
    ) -> None:
        self.df = df
        self.transform = transform
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, dict]:
        row = self.df.iloc[idx]
        image_path = Path(row["filepath"])
        
        # Load image as RGB
        image = Image.open(image_path).convert("RGB")
        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        metadata = {
            "filepath": str(image_path),
            "filename": row["filename"],
            "modality": row["modality"],
            "group_id": row["group_id"],
        }

        if self.return_metadata:
            return image, label, metadata
        return image, label
