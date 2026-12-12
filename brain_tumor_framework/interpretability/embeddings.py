"""Embedding extraction and 2D projection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils.io import ensure_dir, save_csv
from utils.plotting import plot_scatter


@torch.no_grad()
def extract_embeddings(model, dataloader, device):
    model.eval()
    feats = []
    meta = []
    for batch in dataloader:
        images = batch["image"].to(device)
        features = model.forward_features(images).detach().cpu().numpy()
        feats.append(features)
        for i in range(len(batch["filepath"])):
            meta.append(
                {
                    "filepath": batch["filepath"][i],
                    "modality": batch["modality"][i],
                    "true_label": int(batch["label"][i]),
                }
            )
    return np.concatenate(feats, axis=0), pd.DataFrame(meta)


def run_embeddings(model, dataloader, device, out_dir: str | Path, method: str = "umap", max_samples: int = 3000):
    out_dir = ensure_dir(out_dir)
    feats, meta = extract_embeddings(model, dataloader, device)
    if len(feats) > max_samples:
        idx = np.random.default_rng(1).choice(len(feats), size=max_samples, replace=False)
        feats = feats[idx]
        meta = meta.iloc[idx].reset_index(drop=True)
    pca = PCA(n_components=min(50, feats.shape[1]))
    reduced = pca.fit_transform(feats)
    if method == "umap":
        from umap import UMAP

        coords = UMAP(n_components=2, random_state=1).fit_transform(reduced)
    else:
        coords = TSNE(n_components=2, random_state=1, init="pca").fit_transform(reduced)
    meta["x"] = coords[:, 0]
    meta["y"] = coords[:, 1]
    save_csv(meta, Path(out_dir) / "embedding_coordinates.csv")
    plot_scatter(meta["x"].to_numpy(), meta["y"].to_numpy(), meta["true_label"], Path(out_dir) / "embedding_by_class.png")
    plot_scatter(meta["x"].to_numpy(), meta["y"].to_numpy(), meta["modality"], Path(out_dir) / "embedding_by_modality.png")
