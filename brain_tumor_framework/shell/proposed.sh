#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="/home/mithon-hossain/projects/Dataset"
BEST_CHECKPOINT="outputs/proposed_uncertainty_pipeline/seed_1/checkpoints/best.pt"

cd "$ROOT_DIR"

python scripts/make_splits.py --config configs/default.yaml --data-root "$DATA_ROOT"
python scripts/train.py --config configs/uncertainty.yaml --data-root "$DATA_ROOT" --modality combined --seed 1 --experiment-name proposed_uncertainty_pipeline
python scripts/run_uncertainty.py --config configs/uncertainty.yaml --data-root "$DATA_ROOT" --checkpoint "$BEST_CHECKPOINT"
python scripts/run_interpretability.py --config configs/uncertainty.yaml --data-root "$DATA_ROOT" --checkpoint "$BEST_CHECKPOINT"
python scripts/summarize_results.py --outputs-root outputs
python scripts/generate_paper_tables.py --outputs-root outputs
python scripts/generate_paper_figures.py --outputs-root outputs
