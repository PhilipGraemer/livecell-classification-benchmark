# livecell-classification-benchmark

Controlled single-cell classification benchmark comparing CNN, Vision Transformer, and domain-specific self-supervised architectures (including PhaseDINO) on [LIVECell](https://sartorius-research.github.io/LIVECell/).

> [!IMPORTANT]
> **Repository status:** Version 0.2 introduces a revised dataset construction and provenance pipeline with explicit source-image-disjoint partitioning (assigning all 30 shared train/validation source images / 1,710 annotations exclusively to validation) and deterministic native-resolution HDF5/Parquet manifests. Patch `v0.2.1` enforces configuration-isolated run directories (`reruns/<run_id>/`), exclusive run locking (`_RUN_LOCK.json`), atomic checkpoint/metadata I/O, fingerprint-verified `--resume`, and strict pre-evaluation checkpoint verification. Benchmark results under the verified v0.2 protocol are pending re-evaluation and are intentionally omitted here.

## Canonical Dataset Specification

Eight cell lines in fixed canonical order:

`A172, BT474, BV2, Huh7, MCF7, SHSY5Y, SKOV3, SkBr3`

| Partition | Source images | Cell crops |
|---|---:|---:|
| Train | 3,158 | 1,016,866 |
| Validation | 569 | 183,320 |
| Test | 1,512 | 462,261 |

- **Validation precedence:** annotations from source images shared between `livecell_coco_train.json` and `livecell_coco_val.json` belong exclusively to Validation.
- **Test disjointness:** any source-image overlap with Test triggers a hard failure.
- **Atomic completion marker:** dataset builds finalize with `_BUILD_COMPLETE.json`; interrupted builds are rejected by all downstream consumers.

## Installation & Environment

1. **Install CUDA-matched PyTorch first** (example for CUDA 12.1 — substitute your cluster module or wheel URL):
   ```bash
   pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu121
   ```
2. **Install this repository and pinned scientific packages:**
   ```bash
   git clone https://github.com/PhilipGraemer/livecell-classification-benchmark.git
   cd livecell-classification-benchmark
   git checkout v0.2.1
   pip install -e ".[dev]"
   ```
   See [environments/requirements-core.txt](environments/requirements-core.txt) for exact tested package versions (`Python 3.12.16`, `timm==1.0.31`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `h5py==3.16.0`, `pyarrow==26.0.1`).

## Workflow

### 1. Build and Audit the Verified Dataset

```bash
python scripts/build_dataset.py \
    --annotations-dir /path/to/LIVECell/annotations \
    --train-val-images-dir /path/to/LIVECell/images \
    --test-images-dir /path/to/LIVECell/livecell_test_images \
    --output-dir /path/to/verified_livecell \
    --subset-fractions 0.01 0.1 \
    --subset-seed 123 \
    --write-fixed-scale-pad-meta \
    --progress

python scripts/audit_dataset.py \
    --data-root /path/to/verified_livecell \
    --annotations-dir /path/to/LIVECell/annotations \
    --train-val-images-dir /path/to/LIVECell/images \
    --test-images-dir /path/to/LIVECell/livecell_test_images \
    --verify-pixel-reconstruction 256 \
    --report-out /path/to/verified_livecell/audit_report.json
```

Read-only historical HDF5 parity check (for verified lexicographically matching subsets `Huh7` and `SKOV3`, plus `test`):

```bash
python scripts/verify_historical_parity.py \
    --verified-dir /path/to/verified_livecell \
    --historical-cells-dir /path/to/historical/Cells \
    --classes Huh7 SKOV3 \
    --report-out parity_report.json
```

Stamp the machine-readable experiment inventory with your built dataset fingerprint:

```bash
python scripts/stamp_inventory.py \
    --data-root /path/to/verified_livecell \
    --inventory configs/experiment_inventory.json \
    --out-json configs/experiment_inventory.stamped.json
```

### 2. Preprocessing Modes

All three modes read from the same native-resolution HDF5 files (`hdf5/{train,val,test}/{CellType}.h5`):

- `legacy_stretch` (**default**, mandatory for matched historical remediation): direct stretch resize to `(img_size, img_size)`.
- `fixed_scale_pad` (morphology-preserving): common isotropic scaling (`target_size / ref_canvas_size`, defaulting to train-only p99 of `max(H, W)`), centered on black `(0,0,0)` pixels; oversized cells downscale to fit.
- `aspect_ratio_pad`: per-cell isotropic resize to fit `(img_size, img_size)` with centered black padding (preserves aspect ratio, not relative cell size).

### 3. Training & Standalone Evaluation

List recovered recipes (`configs/historical_recipes_inventory.json`):

```bash
python scripts/train.py --list-recipes
```

Run training + evaluation (exporting `test_predictions.parquet`):

```bash
python scripts/train.py \
    --recipe swin_b_historical \
    --phase both \
    --data-root /path/to/verified_livecell \
    --output-dir outputs/classification/swin_b \
    --save-predictions
```

Or run standalone evaluation on an existing isolated run directory (`outputs/.../reruns/<run_id>`):

```bash
python scripts/evaluate.py \
    --run-dir outputs/classification/swin_b/reruns/<run_id> \
    --data-root /path/to/verified_livecell \
    --save-predictions
```

### 4. Evaluating PhaseDINO & Baseline DINOv3 Checkpoints (No Code Edits Required)

Use the identically matched recipes `dinov3_vitl16_baseline_template` and `phasedino_dinov3_vitl16_template`:

```bash
# Baseline DINOv3 ViT-L/16 (full fine-tune)
python scripts/train.py \
    --recipe dinov3_vitl16_baseline_template \
    --phase both --data-root /path/to/verified_livecell \
    --probe-mode full --preprocessing-mode fixed_scale_pad \
    --output-dir outputs/phasedino_eval/dinov3_baseline_full --save-predictions

# PhaseDINO ViT-L/16 continuation-pretrained checkpoint (linear probe)
python scripts/train.py \
    --recipe phasedino_dinov3_vitl16_template \
    --pretrained-weights /path/to/phasedino_vitl16.pth \
    --checkpoint-branch teacher \
    --probe-mode linear --preprocessing-mode fixed_scale_pad \
    --data-root /path/to/verified_livecell \
    --output-dir outputs/phasedino_eval/phasedino_linear --save-predictions

# PhaseDINO ViT-L/16 full fine-tuning across 1%, 10%, 100% fractions
python scripts/train.py \
    --recipe phasedino_dinov3_vitl16_template \
    --pretrained-weights /path/to/phasedino_vitl16.pth \
    --checkpoint-branch teacher \
    --probe-mode full --preprocessing-mode fixed_scale_pad \
    --data-fractions 0.01 0.1 1.0 \
    --data-root /path/to/verified_livecell \
    --output-dir outputs/phasedino_eval/phasedino_full --save-predictions
```

### 5. Results Aggregation & Source-Image-Clustered Paired Bootstrap

```bash
python scripts/collect_results.py \
    --results-dirs outputs/classification \
    --inventory configs/experiment_inventory.stamped.json \
    --out-dir outputs/collected

python scripts/compare_models.py \
    --preds-a outputs/phasedino_eval/dinov3_baseline_full/reruns/<baseline_run_id>/test_predictions.parquet \
    --preds-b outputs/phasedino_eval/phasedino_full/reruns/<phasedino_run_id>/test_predictions.parquet \
    --name-a dinov3_vitl16 --name-b phasedino_vitl16 \
    --out-json outputs/comparisons/phasedino_vs_dinov3.json
```

## Slurm Templates

Configurable Slurm templates without cluster-specific hardcoding reside under `slurm/`:

- `slurm/01_build_and_audit_dataset.slurm`
- `slurm/02_train_classification.slurm`
- `slurm/03_evaluate_classification.slurm`

## Tests

```bash
pytest -v
```
