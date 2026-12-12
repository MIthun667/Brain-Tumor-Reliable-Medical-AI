"""Integrated gradients."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.io import ensure_dir


def run_integrated_gradients(model, dataloader, device, out_dir: str | Path, max_samples: int = 24):
    from captum.attr import IntegratedGradients

    out_dir = ensure_dir(out_dir)
    ig = IntegratedGradients(model)
    saved = 0
    model.eval()
    for batch in dataloader:
        images = batch["image"].to(device)
        attrs = ig.attribute(images, baselines=torch.zeros_like(images), n_steps=32)
        attrs = attrs.abs().mean(dim=1).detach().cpu().numpy()
        image_np = images.detach().cpu().numpy()
        for i in range(images.size(0)):
            if saved >= max_samples:
                return
            fig, ax = plt.subplots(1, 2, figsize=(8, 4))
            img = np.transpose(image_np[i], (1, 2, 0))
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            ax[0].imshow(img, cmap="gray")
            ax[0].axis("off")
            ax[1].imshow(attrs[i], cmap="magma")
            ax[1].axis("off")
            fig.savefig(Path(out_dir) / f"integrated_gradients_{saved:03d}.png", bbox_inches="tight")
            fig.savefig(Path(out_dir) / f"integrated_gradients_{saved:03d}.pdf", bbox_inches="tight")
            plt.close(fig)
            saved += 1
