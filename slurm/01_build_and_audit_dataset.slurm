#!/usr/bin/env bash
#SBATCH --job-name=livecell_build_audit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Configurable parameters (override via sbatch --export=ALL,...):
#   PROJECT_ROOT            Path to livecell-classification-benchmark checkout
#   VENV_ACTIVATE           Optional virtualenv/conda activate command or script
#   RAW_ANNOTATIONS_DIR     Directory with livecell_coco_{train,val,test}.json
#   RAW_TRAIN_VAL_IMAGES_DIR Directory with LIVECell train/val source TIFFs
#   RAW_TEST_IMAGES_DIR     Directory with LIVECell test source TIFFs
#   DATA_ROOT               Target verified output directory
#   HISTORICAL_CELLS_DIR    Optional historical HDF5 dir for read-only parity check

set -euo pipefail

: "${PROJECT_ROOT:?Set PROJECT_ROOT to livecell-classification-benchmark path}"
: "${RAW_ANNOTATIONS_DIR:?Set RAW_ANNOTATIONS_DIR}"
: "${RAW_TRAIN_VAL_IMAGES_DIR:?Set RAW_TRAIN_VAL_IMAGES_DIR}"
: "${RAW_TEST_IMAGES_DIR:?Set RAW_TEST_IMAGES_DIR}"
: "${DATA_ROOT:?Set DATA_ROOT}"

if [[ -n "${VENV_ACTIVATE:-}" ]]; then
  # shellcheck disable=SC1090
  source "${VENV_ACTIVATE}"
fi

cd "${PROJECT_ROOT}"
mkdir -p logs "${DATA_ROOT}"

python scripts/build_dataset.py \
  --annotations-dir "${RAW_ANNOTATIONS_DIR}" \
  --train-val-images-dir "${RAW_TRAIN_VAL_IMAGES_DIR}" \
  --test-images-dir "${RAW_TEST_IMAGES_DIR}" \
  --output-dir "${DATA_ROOT}" \
  --subset-fractions 0.01 0.1 \
  --subset-seed 123 \
  --write-fixed-scale-pad-meta \
  --progress

python scripts/audit_dataset.py \
  --data-root "${DATA_ROOT}" \
  --annotations-dir "${RAW_ANNOTATIONS_DIR}" \
  --train-val-images-dir "${RAW_TRAIN_VAL_IMAGES_DIR}" \
  --test-images-dir "${RAW_TEST_IMAGES_DIR}" \
  --verify-pixel-reconstruction 256 \
  --report-out "${DATA_ROOT}/audit_report.json"

python scripts/stamp_inventory.py \
  --data-root "${DATA_ROOT}" \
  --inventory configs/experiment_inventory.json \
  --out-json "${DATA_ROOT}/experiment_inventory.stamped.json"

if [[ -n "${HISTORICAL_CELLS_DIR:-}" ]]; then
  python scripts/verify_historical_parity.py \
    --verified-dir "${DATA_ROOT}" \
    --historical-cells-dir "${HISTORICAL_CELLS_DIR}" \
    --classes Huh7 SKOV3 \
    --report-out "${DATA_ROOT}/parity_report.json"
fi
