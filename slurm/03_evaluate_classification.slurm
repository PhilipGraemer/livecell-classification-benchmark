#!/usr/bin/env bash
#SBATCH --job-name=livecell_cls_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Configurable parameters:
#   PROJECT_ROOT, DATA_ROOT, RUN_DIR
# Optional:
#   CHECKPOINT (default: best_model.pth), TEACHER_LOGITS_TEST, DO_TIMING (0|1)

set -euo pipefail

: "${PROJECT_ROOT:?Set PROJECT_ROOT to livecell-classification-benchmark path}"
: "${DATA_ROOT:?Set DATA_ROOT}"
: "${RUN_DIR:?Set RUN_DIR containing train_meta.json and checkpoint}"

if [[ -n "${VENV_ACTIVATE:-}" ]]; then
  # shellcheck disable=SC1090
  source "${VENV_ACTIVATE}"
fi

cd "${PROJECT_ROOT}"
mkdir -p logs

CMD=(
  python scripts/evaluate.py
  --run-dir "${RUN_DIR}"
  --data-root "${DATA_ROOT}"
  --checkpoint "${CHECKPOINT:-best_model.pth}"
  --do-timing "${DO_TIMING:-1}"
  --save-predictions
)

if [[ -n "${TEACHER_LOGITS_TEST:-}" ]]; then
  CMD+=(--teacher-logits-test "${TEACHER_LOGITS_TEST}")
fi

"${CMD[@]}"
