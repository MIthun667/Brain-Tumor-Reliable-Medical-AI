"""Saliency maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.io import ensure_dir


def run_saliency(model, dataloader, device, out_dir: str | Path, max_samples: int = 24):
    out_dir = ensure_dir(out_dir)
    saved = 0
    model.eval()
    for batch in dataloader:
        images = batch["image"].to(device)
        images.requires_grad_(True)
        logits = model(images)
        logits.sum().backward()
        saliency = images.grad.abs().max(dim=1)[0].detach().cpu().numpy()
        image_np = images.detach().cpu().numpy()
        for i in range(images.size(0)):
            if saved >= max_samples:
                return
            fig, ax = plt.subplots(1, 2, figsize=(8, 4))
            img = np.transpose(image_np[i], (1, 2, 0))
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            ax[0].imshow(img, cmap="gray")
            ax[0].axis("off")
            ax[1].imshow(saliency[i], cmap="inferno")
            ax[1].axis("off")
            fig.savefig(Path(out_dir) / f"saliency_{saved:03d}.png", bbox_inches="tight")
            fig.savefig(Path(out_dir) / f"saliency_{saved:03d}.pdf", bbox_inches="tight")
            plt.close(fig)
            saved += 1
