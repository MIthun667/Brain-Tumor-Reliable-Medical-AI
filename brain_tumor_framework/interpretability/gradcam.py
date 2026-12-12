"""Grad-CAM utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.io import ensure_dir


def _find_target_layer(model):
    candidates = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    if not candidates:
        raise ValueError("No convolutional layer found for Grad-CAM")
    return candidates[-1]


def run_gradcam(model, dataloader, device, out_dir: str | Path, max_samples: int = 24):
    from captum.attr import LayerAttribution, LayerGradCam

    out_dir = ensure_dir(out_dir)
    layer = _find_target_layer(model)
    cam = LayerGradCam(model, layer)
    saved = 0
    model.eval()
    for batch in dataloader:
        images = batch["image"].to(device)
        logits = model(images)
        for i in range(images.size(0)):
            if saved >= max_samples:
                return
            attr = cam.attribute(images[i : i + 1], target=None)
            upsampled = LayerAttribution.interpolate(attr, images[i : i + 1].shape[-2:])
            heatmap = upsampled.squeeze().detach().cpu().numpy()
            heatmap = np.maximum(heatmap, 0)
            heatmap = heatmap / (heatmap.max() + 1e-8)
            image = images[i].detach().cpu().permute(1, 2, 0).numpy()
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)

            fig, ax = plt.subplots(1, 2, figsize=(8, 4))
            ax[0].imshow(image, cmap="gray")
            ax[0].axis("off")
            ax[0].set_title("Original")
            ax[1].imshow(image, cmap="gray")
            ax[1].imshow(heatmap, cmap="jet", alpha=0.45)
            ax[1].axis("off")
            ax[1].set_title("Grad-CAM")
            fig.savefig(Path(out_dir) / f"gradcam_{saved:03d}.png", bbox_inches="tight")
            fig.savefig(Path(out_dir) / f"gradcam_{saved:03d}.pdf", bbox_inches="tight")
            plt.close(fig)
            np.save(Path(out_dir) / f"gradcam_{saved:03d}.npy", heatmap)
            saved += 1
