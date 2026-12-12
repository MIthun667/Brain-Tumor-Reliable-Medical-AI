#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="/home/mithon-hossain/projects/Dataset"

cd "$ROOT_DIR"

python scripts/make_splits.py --config configs/default.yaml --data-root "$DATA_ROOT"

python scripts/train.py --config configs/resnet50.yaml --data-root "$DATA_ROOT" --modality combined --seed 1 --experiment-name ablation_backbone_resnet50
python scripts/train.py --config configs/efficientnet_b0.yaml --data-root "$DATA_ROOT" --modality combined --seed 1 --experiment-name ablation_backbone_efficientnet_b0
python scripts/train.py --config configs/resnet50.yaml --data-root "$DATA_ROOT" --modality MRI --seed 1 --experiment-name ablation_modality_mri_only
python scripts/train.py --config configs/resnet50.yaml --data-root "$DATA_ROOT" --modality CT --seed 1 --experiment-name ablation_modality_ct_only
python scripts/train.py --config configs/uncertainty.yaml --data-root "$DATA_ROOT" --modality combined --seed 1 --experiment-name ablation_uncertainty_mc_dropout
python scripts/train.py --config configs/resnet50.yaml --data-root "$DATA_ROOT" --modality combined --seed 1 --experiment-name ablation_threshold_fixed
python scripts/summarize_results.py --outputs-root outputs
python scripts/generate_paper_tables.py --outputs-root outputs
