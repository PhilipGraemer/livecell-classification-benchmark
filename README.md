# livecell-classification-benchmark

A controlled benchmark comparing CNN and Vision Transformer architectures for single-cell classification on the [LIVECell](https://sartorius-research.github.io/LIVECell/) dataset.

This repository accompanies the manuscript:

> **Pretraining and the CNN–ViT Ranking for Single-Cell Classification: A Controlled Benchmark on LIVECell**
> Philip Graemer, Giuseppe Di Caprio
> *Manuscript in preparation / under review*

> [!IMPORTANT]
> **Dataset-provenance remediation in progress (`verified-split-v2`):**
> This repository is undergoing a dataset-provenance correction to eliminate source-image overlap between training and validation (30 shared source images / 1,710 annotations reassigned exclusively to validation) and replace ZIP-order/lexicographic index reconstruction with deterministic direct-to-HDF5 packing and cryptographic manifests. Numerical benchmark results from the verified protocol are pending re-evaluation and are intentionally omitted here.

## Canonical dataset specification

The benchmark comprises 1,662,447 masked RGB single-cell crops across eight LIVECell cell lines in canonical order:

`A172, BT474, BV2, Huh7, MCF7, SHSY5Y, SKOV3, SkBr3`

| Partition | Source images | Cell crops |
|---|---:|---:|
| Training | 3,158 | 1,016,866 |
| Validation | 569 | 183,320 |
| Test | 1,512 | 462,261 |

- Annotations from the 30 source images shared by `livecell_coco_train.json` and `livecell_coco_val.json` are assigned exclusively to **Validation** (validation precedence).
- Any source-image overlap involving the **Test** partition causes a hard failure.
- Within each `(partition, class)`, samples are ordered deterministically by lexicographic crop filename (`<CellType>/<source_stem>_ann_<annotation_id>.tif`).
- Reduced-data training experiments sample strictly from the verified training partition using stratified sampling with `subset_seed=123`.

## Installation

```bash
git clone https://github.com/PhilipGraemer/livecell-classification-benchmark.git
cd livecell-classification-benchmark
pip install -e ".[dev]"
```

## Step 1: Build and audit the verified dataset

Construct 24 per-partition-per-class native-resolution HDF5 files (`hdf5/{train,val,test}/{CellType}.h5`), path-independent Parquet manifests, SHA-256 fingerprints, persisted `subset_seed=123` subset manifests, and a `_BUILD_COMPLETE.json` completion marker directly from LIVECell TIFF images and COCO JSON annotations:

```bash
python scripts/build_dataset.py \
    --annotations-dir /path/to/LIVECell/annotations \
    --train-val-images-dir /path/to/LIVECell/images \
    --test-images-dir /path/to/LIVECell/livecell_test_images \
    --output-dir /path/to/verified_livecell \
    --progress
```

Run an independent read-only audit (including optional raw COCO verification and sampled pixel reconstruction from source TIFFs):

```bash
python scripts/audit_dataset.py \
    --data-root /path/to/verified_livecell \
    --annotations-dir /path/to/LIVECell/annotations \
    --train-val-images-dir /path/to/LIVECell/images \
    --test-images-dir /path/to/LIVECell/livecell_test_images \
    --verify-pixel-reconstruction 256 \
    --report-out audit_report.json
```

Read-only parity check against historical ARCHIE HDF5 files (`Huh7`, `SKOV3`, and `<CellType>_test.h5`):

```bash
python scripts/verify_historical_parity.py \
    --verified-dir /path/to/verified_livecell \
    --historical-cells-dir /path/to/historical/LIVECell/Cells \
    --classes Huh7 SKOV3 \
    --report-out parity_report.json
```

## Preprocessing modes

All three preprocessing modes operate on the same verified native-resolution HDF5 crops without data duplication:

1. `legacy_stretch` (**default**, mandatory for matched benchmark remediation): direct stretch resize to `(img_size, img_size)` reproducing the historical preprocessing.
2. `fixed_scale_pad` (opt-in for morphology-preserving / PhaseDINO evaluation): isotropic scaling by `target_size / ref_canvas_size` (defaulting to the training-split-only p99 of `max(H, W)`), centered on a black `(0, 0, 0)` canvas, downscaling oversized cells to fit rather than cropping.
3. `aspect_ratio_pad` (opt-in): isotropically resizes each cell to fit the canvas before centered black padding (preserves per-cell aspect ratio, not relative cell size).

## Step 2: Training and evaluation

Inspect the machine-readable inventory of recovered historical recipes (`configs/historical_recipes_inventory.json`):

```bash
python scripts/train.py --list-recipes
```

Run a verified recipe or custom configuration:

```bash
# Matched historical recipe on verified dataset
python scripts/train.py \
    --recipe custom_cnn_historical \
    --phase both \
    --data-root /path/to/verified_livecell \
    --output-dir output/custom_cnn

# Local pretrained / DINOv3 ViT-L/16 PhaseDINO checkpoint (full fine-tune or linear probe)
python scripts/train.py \
    --recipe phasedino_dinov3_vitl16_template \
    --pretrained-weights /path/to/phasedino_vitl16.pth \
    --probe-mode linear \
    --preprocessing-mode fixed_scale_pad \
    --data-root /path/to/verified_livecell \
    --output-dir output/phasedino_linear
```

## Repository structure

```text
├── configs/
│   └── historical_recipes_inventory.json  # Recovered ARCHIE recipes + provenance status
├── livecell_classification/
│   ├── config.py            # Canonical classes, expected counts, defaults
│   ├── data.py              # Datasets, manifest loaders, 3 preprocessing modes
│   ├── dataset/
│   │   ├── audit.py         # Read-only audit + COCO & pixel reconstruction checks
│   │   ├── builder.py       # Direct TIFF+COCO -> 24-file atomic HDF5 packer
│   │   ├── coco_splits.py   # Validation precedence, disjointness, lexicographic sort
│   │   └── manifest.py      # Parquet manifests, SHA-256 fingerprints, completion marker
│   ├── evaluation.py        # Accuracy, macro-F1, balanced acc, ECE, teacher agreement
│   ├── models/
│   │   ├── __init__.py      # Model factory (timm + custom + local checkpoints)
│   │   ├── checkpoints.py   # Local/PhaseDINO loader & full/linear probing
│   │   ├── custom_cnn.py    # Plain convolutional baseline
│   │   └── resnet2.py       # CNN with residual blocks
│   ├── optim.py             # Recipe-faithful LLRD parameter groups and EMA
│   ├── plotting.py          # Training curves, confusion matrices
│   ├── recipes.py           # Inventory loader & unresolved-recipe guard
│   ├── system.py            # Hardware/software spec logging
│   ├── timing.py            # GPU-only and end-to-end benchmarks
│   ├── training.py          # Training loop with grad accum, AMP, EMA, checkpointing
│   └── utils.py             # Seeds, CSV export
├── scripts/
│   ├── build_dataset.py     # CLI: build verified 24-file dataset & manifests
│   ├── audit_dataset.py     # CLI: read-only integrity & COCO/pixel audit
│   ├── verify_historical_parity.py # CLI: read-only parity check vs ARCHIE HDF5s
│   └── train.py             # CLI: unified training & evaluation runner
└── tests/
    ├── test_package.py
    ├── test_dataset_m1.py
    └── test_m2_runners_and_audit.py
```

## Tests

```bash
pytest -v
```

## License

MIT
