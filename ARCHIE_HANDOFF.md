# ARCHIE Handover Guide (`livecell-classification-benchmark`)

Execution handbook for the ARCHIE experimental execution agent running dataset construction, parity checks, benchmark remediation, and PhaseDINO evaluations (`v0.2.1` on `main`).

---

## 1. Installation and Environment Setup

1. Create a clean Python 3.12 (or >=3.9) environment on ARCHIE and install **CUDA-matched PyTorch + torchvision** first (do not overwrite CUDA builds with CPU wheels):
   ```bash
   pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu121
   ```
2. Install `livecell-classification-benchmark` (`v0.2.1` on `main`):
   ```bash
   git clone https://github.com/PhilipGraemer/livecell-classification-benchmark.git
   cd livecell-classification-benchmark
   git checkout v0.2.1
   pip install -e ".[dev]" --no-deps  # or install remaining deps from environments/requirements-core.txt
   pip install timm==1.0.31 numpy==2.5.5 scikit-learn==1.9.1 Pillow==13.0.0 "pycocotools>=2.0.7" h5py==3.16.0 pyarrow==26.0.1 matplotlib tqdm pytest ruff
   # Optional: pip install seaborn>=0.12  (or pip install -e ".[plotting]")
   ```

## 2. Raw Dataset Requirements

Verify on disk before building:
- COCO annotations directory containing:
  - `livecell_coco_train.json`
  - `livecell_coco_val.json`
  - `livecell_coco_test.json`
- Source TIFF directories (`--train-val-images-dir` and `--test-images-dir`) matching file paths referenced in COCO `images[].file_name`.
- Expected canonical counts after validation-precedence deduplication:
  - **Train**: `3,158` source images / `1,016,866` cell crops (all 30 shared train/val source images reassigned exclusively to validation -> `1,710` annotations moved).
  - **Validation**: `569` source images / `183,320` cell crops.
  - **Test**: `1,512` source images / `462,261` cell crops (zero overlap allowed).

## 3. Dataset Construction and Independent Audit Commands

Build atomically (finalizes with `_BUILD_COMPLETE.json`) and persist stratified `1%` and `10%` (`subset_seed=123`) training subsets + `fixed_scale_pad` metadata:

```bash
python scripts/build_dataset.py \
  --annotations-dir "$RAW_ANNOTATIONS_DIR" \
  --train-val-images-dir "$RAW_TRAIN_VAL_IMAGES_DIR" \
  --test-images-dir "$RAW_TEST_IMAGES_DIR" \
  --output-dir "$DATA_ROOT" \
  --subset-fractions 0.01 0.1 \
  --subset-seed 123 \
  --write-fixed-scale-pad-meta \
  --progress
```

Run the independent read-only audit (directly against raw COCO JSONs + TIFF pixel reconstruction):

```bash
python scripts/audit_dataset.py \
  --data-root "$DATA_ROOT" \
  --annotations-dir "$RAW_ANNOTATIONS_DIR" \
  --train-val-images-dir "$RAW_TRAIN_VAL_IMAGES_DIR" \
  --test-images-dir "$RAW_TEST_IMAGES_DIR" \
  --verify-pixel-reconstruction 256 \
  --report-out "$DATA_ROOT/audit_report.json"
```

## 4. Historical Parity Checks

Run read-only parity verification against the historical ARCHIE HDF5 files (`Huh7`, `SKOV3`, and `test` partitions):

```bash
python scripts/verify_historical_parity.py \
  --verified-dir "$DATA_ROOT" \
  --historical-cells-dir "$HISTORICAL_CELLS_DIR" \
  --classes Huh7 SKOV3 \
  --report-out "$DATA_ROOT/parity_report.json"
```

Do **not** delete or overwrite historical ARCHIE HDF5 files.

## 5. Outstanding Recipe-Verification Requirements

Inspect historical Slurm submission scripts (`*.slurm`/`*.sh`) and archived `train_meta.json` / `experiment_config.json` files on ARCHIE **before** launching full production sweeps:

1. **Blocked missing scripts (`verification_status="unresolved_script_not_staged"`):**
   - `resnet2_baseline_unresolved`: recover `train_resnet2_baseline.py` and confirm seed/hyperparameter settings before running.
   - `enb0_baseline_unresolved`: recover `train_b0_baseline.py` and verify exact `timm` ID (`efficientnet_b0` vs `tf_efficientnet_b0.ns_jft_in1k`) and hyperparameters.
2. **Slurm CLI override verification (`script_defaults_verify_slurm_overrides`):**
   - Confirm exact production `seeds`, `data_fractions`, `epochs`, `lr`, `batch_size`, `--teacher-max`, and `--label-smoothing` flags passed to `enb5_reruns.py`, `swin_reruns.py`, `vit_reruns.py`, `dinov3_reruns.py`, `nigoki_reruns.py`, and `nigiri_reruns.py`.
3. **Evaluation interpolation flag (`eval_match_teacher_max_interp`):**
   - Confirm whether Swin/ViT historical runs used bilinear eval or matched bicubic eval when `--teacher-max` was enabled.

## 6. Smoke-Test Commands

Before submitting cluster jobs:

```bash
pytest -v tests
ruff check --select F livecell_classification scripts tests
python scripts/train.py --list-recipes
```

## 7. Experiment Inventory and Execution Order

1. Stamp `configs/experiment_inventory.json` with your built dataset fingerprint:
   ```bash
   python scripts/stamp_inventory.py \
     --data-root "$DATA_ROOT" \
     --inventory configs/experiment_inventory.json \
     --out-json "$DATA_ROOT/experiment_inventory.stamped.json"
   ```
2. Execution order:
   - **Step A**: Run `slurm/01_build_and_audit_dataset.slurm` and confirm `"status": "passed"` in `audit_report.json` + parity report.
   - **Step B**: Run verified historical remediation runs using `legacy_stretch` (see `ready` and `ready_verify_slurm_overrides` entries in stamped inventory, after confirming ARCHIE Slurm overrides).
   - **Step C**: Pass trained teacher checkpoints (`eva02` / `enb5`) cleanly to the `livecell-distillation` pipeline (`04_cache_teacher_logits.slurm` -> `05_distill_student.slurm`).
   - **Step D (Optional Research / Future)**: Evaluate PhaseDINO & baseline DINOv3 ViT-L/16 with identical recipes (`dinov3_vitl16_baseline_template`, `phasedino_dinov3_vitl16_template`).

## 8. Required Outputs, Run Isolation (`v0.2.1`), and Results Aggregation

Each training run writes into a unique configuration-derived directory `<output_dir>/reruns/<run_id>/` keyed by architecture, image size, `patch_size_override`, initialization/method, `probe_mode`, `llrd_factor`, preprocessing mode, seed, data fraction, and canonical SHA-256 `config_fingerprint` hash (`run_config.json`).

- **Concurrency & overwrite protection**: An exclusive OS lock (`_RUN_LOCK.json`) prevents concurrent writers from colliding. Completed or existing run directories refuse accidental overwrites unless `--overwrite` or `--resume` is explicitly passed.
- **Verified resume (`--resume`)**: Validates stored `config_fingerprint` before restoring `resume_state.pth`.
- **Pre-evaluation verification**: Both `scripts/evaluate.py` and `scripts/train.py --phase eval` verify `run_id`, `config_fingerprint`, model architecture, `patch_size_override`, `img_size`, `global_pool`, and on-disk checkpoint SHA-256 before loading weights.

Every completed run directory must contain:
- `run_config.json` & `_RUN_COMPLETE.json`
- `best_model.pth` (and `best_model_acc.pth` when `checkpoint_selection="dual"`)
- `train_meta.json` (recording `run_id`, `config_fingerprint`, `dataset_fingerprint`, `split_fingerprints`, `subset_fingerprint`, `checkpoint_sha256`, `checkpoint_sha256_map`, `git_commit`)
- `eval_results.json` (recording `test_accuracy`, `macro_f1`, `balanced_accuracy`, `ece`, `per_class_recall`, `confusion_matrix`, timing, memory)
- `test_predictions.parquet` (`--save-predictions`, containing `sample_id`, `source_image`, `label`, `prediction`, `prob_0`..`prob_7`)

Collect and aggregate across distinct seeds (rejects duplicate `(config, seed)` runs cleanly):

```bash
python scripts/collect_results.py \
  --results-dirs "$OUTPUT_ROOT" \
  --inventory "$DATA_ROOT/experiment_inventory.stamped.json" \
  --out-dir "$OUTPUT_ROOT/collected"
```

## 9. Known Limitations, Warning Categorization & Unresolved Settings

- **Pytest / runtime warnings**:
  - `PydanticDeprecatedSince20` (`json_encoders` deprecation): transitive dependency import warning (`pydantic`/`albumentations`), no project code impact.
  - `pycocotools/mask.py:89,91` (`DeprecationWarning: __array__ implementation doesn't accept a copy keyword`): upstream C-extension warning under NumPy 2.x during RLE decoding; mask outputs verified intact.
  - Both are harmless upstream dependency warnings; training behavior and math remain untouched.
- **Historical vs Released Distinction**: Any tables omitted from `README.md` are intentionally withheld until verified re-evaluation completes.
- **PhaseDINO Checkpoint Verification**: Synthetic DINOv3 tests pass locally; validation against an actual continuation-pretrained PhaseDINO `.pth` checkpoint must be verified when the real checkpoint is supplied on ARCHIE.
