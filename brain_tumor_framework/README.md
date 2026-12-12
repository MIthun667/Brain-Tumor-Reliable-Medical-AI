# Brain Tumor Framework

Paper-ready deep learning framework for binary brain tumor classification from 2D MRI and CT images. The codebase is designed for reproducible research, modality-specific experiments, uncertainty estimation, calibration, interpretability, ablation studies, and publication-oriented reporting.

## Project Scope

This repository supports:

- Combined MRI+CT binary classification
- MRI-only and CT-only training/evaluation
- Standard CNN backbones including `resnet50` and `efficientnet_b0`
- Optional `timm` backbones
- MC Dropout uncertainty estimation
- Calibration, selective prediction, and uncertainty-quality analysis
- Interpretability with Grad-CAM, saliency, integrated gradients, occlusion, embeddings, and error galleries
- Multi-seed runs, bootstrap confidence intervals, and statistical testing
- Automatic figure/table generation for manuscripts

## Expected Dataset Layout

The framework expects the raw dataset root to contain:

```text
Dataset/
├── Brain Tumor MRI images/
│   ├── Healthy/
│   ├── Tumor/
│   └── MRI image source.txt
└── Brain Tumor CT scan Images/
    ├── Healthy/
    ├── Tumor/
    └── CT image source.txt
```

Label mapping:

- `Healthy -> 0`
- `Tumor -> 1`

MRI tumor subtype names inside filenames are preserved for metadata but treated as one binary tumor class.

## Installation

```bash
cd /home/mithon-hossain/projects/Dataset/brain_tumor_framework
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Quick Start

### 1. Generate manifest and splits

```bash
python scripts/make_splits.py \
  --config configs/default.yaml \
  --data-root /home/mithon-hossain/projects/Dataset
```

This creates:

- dataset manifest CSV
- train/val/test split CSV files
- split summary tables

### 2. Train combined baseline

```bash
python scripts/train.py \
  --config configs/resnet50.yaml \
  --data-root /home/mithon-hossain/projects/Dataset \
  --experiment-name baseline_resnet50_combined
```

### 3. Train MRI-only or CT-only

```bash
python scripts/train.py \
  --config configs/efficientnet_b0.yaml \
  --data-root /home/mithon-hossain/projects/Dataset \
  --modality MRI \
  --experiment-name mri_only_efficientnet_b0

python scripts/train.py \
  --config configs/efficientnet_b0.yaml \
  --data-root /home/mithon-hossain/projects/Dataset \
  --modality CT \
  --experiment-name ct_only_efficientnet_b0
```

### 4. Evaluate with uncertainty and calibration

```bash
python scripts/run_uncertainty.py \
  --config configs/uncertainty.yaml \
  --data-root /home/mithon-hossain/projects/Dataset \
  --checkpoint outputs/baseline_resnet50_combined/seed_1/checkpoints/best.pt
```

### 5. Generate interpretability outputs

```bash
python scripts/run_interpretability.py \
  --config configs/uncertainty.yaml \
  --data-root /home/mithon-hossain/projects/Dataset \
  --checkpoint outputs/baseline_resnet50_combined/seed_1/checkpoints/best.pt
```

## Shell Pipelines

- `shell/baseline.sh`: combined and modality-specific baselines across seeds
- `shell/proposed.sh`: best honest proposed configuration with uncertainty, threshold optimization, calibration, and interpretability
- `shell/ablation.sh`: backbone, modality, loss, uncertainty, dropout, MC passes, thresholding ablations
- `shell/interpretability.sh`: explainability suite for a saved checkpoint
- `shell/all_runs.sh`: end-to-end paper reproduction workflow

Run from repository root:

```bash
bash shell/baseline.sh
bash shell/proposed.sh
bash shell/ablation.sh
bash shell/interpretability.sh
bash shell/all_runs.sh
```

## Output Structure

Every experiment directory contains:

- `config.yaml`
- `train_log.csv`
- `val_metrics.json`
- `test_metrics.json`
- `per_sample_predictions.csv`
- `calibration.csv`
- `uncertainty_metrics.json`
- `confusion_matrix.csv`
- `normalized_confusion_matrix.csv`
- `roc_curve.csv`
- `pr_curve.csv`
- `risk_coverage.csv`
- `figures/`
- `interpretability/`
- `checkpoints/best.pt`
- `checkpoints/last.pt`

## Recommended Reproduction Order

1. Generate manifest and splits with `scripts/make_splits.py`
2. Run `shell/baseline.sh`
3. Run `shell/proposed.sh`
4. Run `shell/ablation.sh`
5. Run `shell/interpretability.sh`
6. Run `scripts/generate_paper_tables.py`
7. Run `scripts/generate_paper_figures.py`

## Honest Proposed Setting

The default “proposed” setting in this repository means:

`best modality-aware experimental configuration with uncertainty estimation and selective prediction`

This codebase includes a multimodal paired-data scaffold for future extension, but it does not claim paired MRI-CT fusion unless paired subjects are explicitly provided later.
