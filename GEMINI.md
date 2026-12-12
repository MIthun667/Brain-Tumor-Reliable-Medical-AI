# Gemini Project Mandates: Brain Tumor Framework

This project is a deep learning framework for binary brain tumor classification from 2D MRI and CT images, focused on reproducibility, modality-specific experiments, and interpretability.

## Project Architecture & Directory Mapping

- **`Brain Tumor CT scan Images/` & `Brain Tumor MRI images/`**: Raw dataset root. Do not modify or move these images directly.
- **`brain_tumor_framework/`**: The core research and execution codebase.
    - **`configs/`**: YAML configuration files for models, training, and uncertainty estimation.
    - **`data/`**: Dataset manifests, split files (CSV), and data loading logic.
    - **`models/`**: Architecture definitions (ResNet, EfficientNet, timm backbones).
    - **`scripts/`**: Primary entry points for splitting, training, uncertainty, and interpretability.
    - **`training/`**: Core training loops, loss functions, and optimization logic.
    - **`evaluation/`**: Metrics, calibration, and uncertainty-quality analysis.
    - **`interpretability/`**: Grad-CAM, Saliency, Integrated Gradients, and embedding visualizations.
    - **`utils/`**: Logging, checkpointing, and visualization helpers.
    - **`outputs/`**: Experiment results, logs, metrics, and generated figures.
    - **`shell/`**: Pre-defined bash pipelines for baseline, proposed, and ablation runs.

## Technical Stack

- **Core**: Python 3.10+, PyTorch >= 2.2.0, Torchvision >= 0.17.0
- **Model Library**: `timm` for advanced backbones.
- **Interpretability**: `captum` for attribution methods and UMAP for embeddings.
- **Data Handling**: Pandas, NumPy, Pillow.
- **Config Management**: PyYAML.

## Operational Mandates

### 1. Workflow & Execution
- **Modality Handling**: Always clarify if a task applies to MRI-only, CT-only, or Combined modalities.
- **Script-First**: Perform operations (splitting, training, eval) using the scripts in `scripts/` or pipelines in `shell/`. Do not manually manipulate split CSVs or manifests.
- **Config-Driven**: Any changes to model parameters or training hyperparams should be made in `configs/` or via a new config file, rather than hardcoding in scripts.
- **Reproducibility**: Ensure all training/evaluation runs use consistent seeds (defined in configs).

### 2. Data Integrity
- **Manifest Generation**: Use `scripts/make_splits.py` to regenerate manifests if the raw dataset structure changes.
- **Pathing**: Use absolute paths or project-root relative paths (e.g., `/home/mithon-hossain/projects/Dataset/...`) as expected by the scripts.

### 3. Coding Standards
- **Typing**: Use Python type hints for all new functions and class methods.
- **Documentation**: Maintain docstrings for modules and complex logic, especially in `models/` and `training/`.
- **Consistency**: Follow the existing structure of `scripts/train.py` and `scripts/run_uncertainty.py` when adding new execution scripts.

### 4. Evaluation & Reporting
- **Metric Verification**: Use the `evaluation/` module for consistency in reporting Accuracy, F1, AUC, and Calibration metrics.
- **Visualization**: Figures for manuscripts should be generated via `scripts/generate_paper_figures.py` to ensure consistent styling.

## Contextual Guidance
- When asked to analyze results, look into the `outputs/` directory for `val_metrics.json`, `test_metrics.json`, and `per_sample_predictions.csv`.
- For model debugging, refer to the architecture definitions in `models/` and the specific YAML config used for the run.
- To reproduce the full paper workflow, refer to `shell/all_runs.sh`.
