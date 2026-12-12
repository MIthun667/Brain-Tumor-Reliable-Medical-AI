#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="/home/mithon-hossain/projects/Dataset"
CHECKPOINT="${1:-outputs/proposed_uncertainty_pipeline/seed_1/checkpoints/best.pt}"

cd "$ROOT_DIR"

python scripts/run_interpretability.py --config configs/uncertainty.yaml --data-root "$DATA_ROOT" --checkpoint "$CHECKPOINT"
