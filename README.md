# Brain Tumor Classification: Reliable Medical AI Framework

A publication-ready deep learning framework for binary brain tumor classification from 2D MRI and CT images. This project prioritizes **reproducibility**, **fairness**, and **reliability** through uncertainty estimation, selective prediction, and rigorous ablation studies.

## Project Purpose
To provide a scientifically sound benchmark for brain tumor classification that moves beyond simple accuracy by incorporating:
- **Joint-modality training**: Robustly learning from heterogeneous MRI and CT sources.
- **Uncertainty Estimation**: Quantifying "model doubt" via Monte Carlo Dropout.
- **Selective Prediction**: Optimizing the Risk-Coverage trade-off for clinical safety.
- **Fairness & Leakage Prevention**: Group-aware splitting to prevent patient-level data leakage.

## Dataset Assumptions
- **Source Layout**: Expects `Brain Tumor MRI images/` and `Brain Tumor CT scan Images/` in the data root.
- **Labels**: `Healthy (0)` and `Tumor (1)`.
- **Modality**: Images are 2D slices. The framework handles them as "Joint" (multi-source single-encoder) by default.

## Fairness & Leakage Fixes
1. **Patient-Level Grouping**: We use a refined regex and directory-based strategy to infer Patient IDs. This ensures that slices from the same patient do not bleed across Train/Val/Test splits.
2. **Audit Reports**: Every manifest and split generation produces an audit report in `outputs/audits/` to detect suspicious group sizes or class imbalances.
3. **Stratified Group Splitting**: Splitting is performed at the group (patient) level while maintaining stratification across both Label and Modality.

## Experimental Matrix
The framework supports a modular ablation and comparison suite:
- **Backbones**: ResNet (18, 50, 101), DenseNet121, EfficientNet-B0, MobileNetV2, ViT-B/16.
- **Uncertainty**: None vs. MC Dropout ($T=30$ passes).
- **Calibration**: None vs. Temperature Scaling.
- **Thresholding**: Fixed (0.5) vs. Validation-Optimized (maximizing F1).
- **Heads**: `mlp_v1` (Simple) vs. `mlp_v2` (BatchNorm + Deep MLP).
- **Augmentation**: `light`, `moderate`, `strong_medical_safe`.

## Quick Start: Execution Commands

### 1. Data Audit & Split Generation
```bash
python scripts/make_splits.py --config configs/default.yaml --data-root ../
```

### 2. Training a Model
```bash
python scripts/train.py --config configs/experiments/resnet50_baseline.yaml
```

### 3. Running Ablations (Multi-seed)
```bash
bash shell/ablation.sh
```

### 4. Uncertainty & Selective Prediction Evaluation
```bash
python scripts/run_uncertainty.py --checkpoint outputs/experiments/resnet50_baseline/seed_1/checkpoints/best.pt --config configs/experiments/resnet50_uncertainty.yaml
```

### 5. Aggregate Results & Generate Figures
```bash
python scripts/summarize_results.py
python scripts/generate_paper_plots.py
```

## Expected Output Structure
```text
outputs/
├── audits/               # Manifest and Split audit reports
├── manifests/            # Generated dataset CSVs
├── splits/               # CSVs defining train/val/test per seed
├── experiments/          # Model-specific results
│   ├── resnet50_baseline/
│   │   ├── seed_1/
│   │   │   ├── checkpoints/
│   │   │   ├── figures/
│   │   │   ├── test_metrics.json
│   │   │   └── per_sample_predictions.csv
├── aggregated/           # Summarized results across seeds
│   ├── tables/           # CSV and LaTeX tables
│   └── figures/          # Publication-ready PNG/PDF plots
```

## Reproducibility
All experiments are governed by deterministic seeds (default 1-5). Use the provided YAML configs in `configs/` to ensure identical hyperparameters across runs.
