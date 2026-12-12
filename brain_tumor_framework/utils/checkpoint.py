"""Checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch

from utils.io import ensure_dir


def save_checkpoint(state: Dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    torch.save(state, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Dict:
    return torch.load(path, map_location=map_location)


def maybe_resume(path: Optional[str | Path], model, optimizer=None, scheduler=None, map_location: str = "cpu") -> int:
    if not path:
        return 0
    checkpoint = load_checkpoint(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and checkpoint.get("scheduler_state") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    return int(checkpoint.get("epoch", 0)) + 1
