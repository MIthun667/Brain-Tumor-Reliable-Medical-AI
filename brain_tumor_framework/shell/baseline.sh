#!/usr/bin/env bash
set -euo pipefail

# This script runs the baseline experiments using the hardcoded data_root in configs.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS=(1 2 3 4 5)

cd "$ROOT_DIR"

# Step 1. Prepare Data Splits
python scripts/make_splits.py --config configs/default.yaml

# Step 2. Run Baseline Multi-Seed Training
# Using models from configs/backbones/ which inherit from configs/default.yaml
for seed in "${SEEDS[@]}"; do
  python scripts/train.py --config configs/backbones/resnet50.yaml --modality combined --seed "$seed" --experiment-name baseline_resnet50_combined
  python scripts/train.py --config configs/backbones/efficientnet_b0.yaml --modality combined --seed "$seed" --experiment-name baseline_efficientnet_b0_combined
  python scripts/train.py --config configs/backbones/resnet18.yaml --modality combined --seed "$seed" --experiment-name baseline_resnet18_combined
  python scripts/train.py --config configs/backbones/vgg16_bn.yaml --modality combined --seed "$seed" --experiment-name baseline_vgg16_bn_combined
  python scripts/train.py --config configs/backbones/densenet121.yaml --modality combined --seed "$seed" --experiment-name baseline_densenet121_combined
  python scripts/train.py --config configs/backbones/mobilenet_v2.yaml --modality combined --seed "$seed" --experiment-name baseline_mobilenet_v2_combined
  python scripts/train.py --config configs/backbones/vit_b_16.yaml --modality combined --seed "$seed" --experiment-name baseline_vit_b_16_combined
  
  # Modality-specific baselines
  python scripts/train.py --config configs/backbones/resnet50.yaml --modality MRI --seed "$seed" --experiment-name baseline_resnet50_mri_only
  python scripts/train.py --config configs/backbones/resnet50.yaml --modality CT --seed "$seed" --experiment-name baseline_resnet50_ct_only
done

# Step 3. Summarize all metrics
python scripts/summarize_results.py
