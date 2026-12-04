#!/usr/bin/env bash
#SBATCH --job-name=livecell_cls_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Configurable parameters (override via sbatch --export=ALL,...):
#   PROJECT_ROOT, DATA_ROOT, OUTPUT_ROOT, RECIPE_ID
# Optional overrides:
#   METHODS (e.g. "pretrained"), SEEDS (e.g. "42"), DATA_FRACTIONS (e.g. "1.0"),
#   PREPROCESSING_MODE (legacy_stretch|fixed_scale_pad|aspect_ratio_pad),
#   PRETRAINED_WEIGHTS, CHECKPOINT_BRANCH (teacher|student), PROBE_MODE (full|linear),
#   EXTRA_ARGS

set -euo pipefail

: "${PROJECT_ROOT:?Set PROJECT_ROOT to livecell-classification-benchmark path}"
: "${DATA_ROOT:?Set DATA_ROOT}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
: "${RECIPE_ID:?Set RECIPE_ID (from scripts/train.py --list-recipes)}"

if [[ -n "${VENV_ACTIVATE:-}" ]]; then
  # shellcheck disable=SC1090
  source "${VENV_ACTIVATE}"
fi

cd "${PROJECT_ROOT}"
mkdir -p logs "${OUTPUT_ROOT}"

CMD=(
  python scripts/train.py
  --recipe "${RECIPE_ID}"
  --phase both
  --data-root "${DATA_ROOT}"
  --output-dir "${OUTPUT_ROOT}"
  --save-predictions
)

if [[ -n "${METHODS:-}" ]]; then
  read -r -a _METHODS <<< "${METHODS}"
  CMD+=(--methods "${_METHODS[@]}")
fi
if [[ -n "${SEEDS:-}" ]]; then
  read -r -a _SEEDS <<< "${SEEDS}"
  CMD+=(--seeds "${_SEEDS[@]}")
fi
if [[ -n "${DATA_FRACTIONS:-}" ]]; then
  read -r -a _FRACS <<< "${DATA_FRACTIONS}"
  CMD+=(--data-fractions "${_FRACS[@]}")
fi
if [[ -n "${PREPROCESSING_MODE:-}" ]]; then
  CMD+=(--preprocessing-mode "${PREPROCESSING_MODE}")
fi
if [[ -n "${PRETRAINED_WEIGHTS:-}" ]]; then
  CMD+=(--pretrained-weights "${PRETRAINED_WEIGHTS}")
fi
if [[ -n "${CHECKPOINT_BRANCH:-}" ]]; then
  CMD+=(--checkpoint-branch "${CHECKPOINT_BRANCH}")
fi
if [[ -n "${PROBE_MODE:-}" ]]; then
  CMD+=(--probe-mode "${PROBE_MODE}")
fi
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  read -r -a _EXTRA <<< "${EXTRA_ARGS}"
  CMD+=("${_EXTRA[@]}")
fi

"${CMD[@]}"
