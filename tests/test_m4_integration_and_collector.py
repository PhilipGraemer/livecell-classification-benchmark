"""M4 tests for standalone evaluation, Parquet predictions, bootstrap, collector, inventory, and Slurm templates."""

from __future__ import annotations

import json
import statistics as py_stats
from pathlib import Path
from typing import List

import numpy as np
import pytest
from PIL import Image

from livecell_classification.collector import (
    DuplicateRunError,
    collect_results,
    write_collection_outputs,
)
from livecell_classification.config import CELL_TYPES, NUM_CLASSES
from livecell_classification.dataset import build_verified_dataset
from livecell_classification.dataset.manifest import COMPLETION_MARKER_NAME
from livecell_classification.stats import clustered_paired_bootstrap, load_predictions_parquet
from scripts import collect_results as collect_cli
from scripts import compare_models as compare_cli
from scripts import evaluate as eval_cli
from scripts import stamp_inventory as stamp_cli
from scripts import train as train_cli


def _rect_poly(x: int, y: int, w: int, h: int) -> List[List[float]]:
    return [[float(x), float(y), float(x + w), float(y), float(x + w), float(y + h), float(x), float(y + h)]]


def _build_tiny_dataset(root: Path) -> Path:
    raw = root / "raw"
    ann_dir = raw / "annotations"
    tv_dir = raw / "images_tv"
    test_dir = raw / "images_test"
    ann_dir.mkdir(parents=True, exist_ok=True)
    tv_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    H, W = 64, 64
    train_imgs, val_imgs, test_imgs = [], [], []
    train_anns, val_anns, test_anns = [], [], []
    img_id = 1
    ann_id = 1

    for c_idx, ct in enumerate(CELL_TYPES):
        # Train: 2 images x 3 crops = 6/class (48 total)
        for j in range(2):
            fn = f"{ct}_TR_{j}.tif"
            Image.fromarray(np.full((H, W, 3), 30 + c_idx * 25, dtype=np.uint8)).save(tv_dir / fn, format="TIFF")
            train_imgs.append({"id": img_id, "file_name": fn, "height": H, "width": W})
            for k in range(3):
                x, y = 4 + k * 18, 12
                train_anns.append({
                    "id": ann_id, "image_id": img_id, "category_id": 1,
                    "bbox": [float(x), float(y), 14.0, 14.0],
                    "segmentation": _rect_poly(x, y, 14, 14),
                    "area": 196.0, "iscrowd": 0,
                })
                ann_id += 1
            img_id += 1

        # Val: 1 image x 2 crops
        vfn = f"{ct}_VA.tif"
        Image.fromarray(np.full((H, W, 3), 80 + c_idx * 15, dtype=np.uint8)).save(tv_dir / vfn, format="TIFF")
        val_imgs.append({"id": img_id, "file_name": vfn, "height": H, "width": W})
        for k in range(2):
            val_anns.append({
                "id": ann_id, "image_id": img_id, "category_id": 1,
                "bbox": [6.0 + k * 20, 10.0, 14.0, 14.0],
                "segmentation": _rect_poly(6 + k * 20, 10, 14, 14),
                "area": 196.0, "iscrowd": 0,
            })
            ann_id += 1
        img_id += 1

        # Test: 1 image x 2 crops
        tfn = f"{ct}_TE.tif"
        Image.fromarray(np.full((H, W, 3), 100 + c_idx * 15, dtype=np.uint8)).save(test_dir / tfn, format="TIFF")
        test_imgs.append({"id": img_id, "file_name": tfn, "height": H, "width": W})
        for k in range(2):
            test_anns.append({
                "id": ann_id, "image_id": img_id, "category_id": 1,
                "bbox": [6.0 + k * 20, 10.0, 14.0, 14.0],
                "segmentation": _rect_poly(6 + k * 20, 10, 14, 14),
                "area": 196.0, "iscrowd": 0,
            })
            ann_id += 1
        img_id += 1

    for fname, imgs, anns in (
        ("livecell_coco_train.json", train_imgs, train_anns),
        ("livecell_coco_val.json", val_imgs, val_anns),
        ("livecell_coco_test.json", test_imgs, test_anns),
    ):
        (ann_dir / fname).write_text(
            json.dumps({"info": {}, "categories": [{"id": 1, "name": "cell"}], "images": imgs, "annotations": anns}),
            encoding="utf-8",
        )

    out_dir = root / "verified_ds"
    build_verified_dataset(
        annotations_dir=ann_dir,
        train_val_images_dir=tv_dir,
        test_images_dir=test_dir,
        output_dir=out_dir,
        check_canonical_counts=False,
        subset_fractions=[0.5],
        subset_seed=123,
    )
    return out_dir


def test_evaluate_cli_parquet_export_and_clustered_bootstrap(tmp_path: Path):
    data_root = _build_tiny_dataset(tmp_path)
    out_a = tmp_path / "model_a"
    out_b = tmp_path / "model_b"

    # Train custom_cnn and resnet2 for 1 epoch (phase=train), then evaluate via standalone scripts/evaluate.py.
    run_dirs = {}
    for model, out_root in (("custom_cnn", out_a), ("resnet2", out_b)):
        train_cli.main([
            "--phase", "train",
            "--model", model,
            "--methods", "scratch",
            "--seeds", "42",
            "--data-fractions", "1.0",
            "--epochs", "1",
            "--batch-size", "16",
            "--effective-batch-size", "16",
            "--img-size", "32",
            "--num-workers", "0",
            "--amp", "0",
            "--do-timing", "0",
            "--data-root", str(data_root),
            "--output-dir", str(out_root),
        ])
        meta_files = list((out_root / "reruns").rglob("train_meta.json"))
        assert len(meta_files) == 1
        run_dir = meta_files[0].parent
        run_dirs[model] = run_dir
        assert eval_cli.main([
            "--run-dir", str(run_dir),
            "--data-root", str(data_root),
            "--batch-size", "16",
            "--num-workers", "0",
            "--amp", "0",
            "--save-predictions",
        ]) == 0

        eval_res = json.loads((run_dir / "eval_results.json").read_text(encoding="utf-8"))
        assert eval_res["checkpoint_sha256"] is not None
        assert len(eval_res["confusion_matrix"]) == NUM_CLASSES
        assert (run_dir / "test_predictions.parquet").is_file()

    preds_a_path = run_dirs["custom_cnn"] / "test_predictions.parquet"
    preds_b_path = run_dirs["resnet2"] / "test_predictions.parquet"
    comp_json = tmp_path / "bootstrap_report.json"

    assert compare_cli.main([
        "--preds-a", str(preds_a_path),
        "--preds-b", str(preds_b_path),
        "--name-a", "custom_cnn",
        "--name-b", "resnet2",
        "--n-boot", "50",
        "--seed", "42",
        "--out-json", str(comp_json),
    ]) == 0

    rep = json.loads(comp_json.read_text(encoding="utf-8"))
    assert rep["n_samples"] == 16
    assert rep["n_clusters"] == 8
    assert set(rep["metrics"].keys()) == {"accuracy", "macro_f1", "balanced_accuracy"}

    # Paired bootstrap must reject misaligned sample_ids.
    pa = load_predictions_parquet(preds_a_path)
    pb = load_predictions_parquet(preds_b_path)
    pb["sample_ids"] = list(reversed(pb["sample_ids"]))
    with pytest.raises(ValueError, match="sample_ids mismatch"):
        clustered_paired_bootstrap(pa, pb, n_boot=10)


def test_collector_seed_stats_incomplete_missing_and_duplicate_rejection(tmp_path: Path):
    def _make_run(run_dir: Path, *, seed: int, acc: float, recipe_id: str = "r1", model: str = "m1", create_eval: bool = True, create_ckpt: bool = True):
        run_dir.mkdir(parents=True, exist_ok=True)
        if create_ckpt:
            (run_dir / "best_model.pth").write_bytes(b"ckpt")
        meta = {
            "recipe_id": recipe_id,
            "model": model,
            "method": "pretrained",
            "run_seed": seed,
            "data_fraction": 1.0,
            "subset_seed": 123,
            "preprocessing_mode": "legacy_stretch",
            "dataset_fingerprint": "fp_abc",
            "checkpoint_sha256": f"sha_{seed}",
            "git_commit": "deadbeef",
        }
        (run_dir / "train_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        if create_eval:
            ev = {
                **meta,
                "test_accuracy": acc,
                "macro_f1": acc - 1.0,
                "balanced_accuracy": acc - 0.5,
                "ece": 2.0,
                "per_class_recall": [acc] * NUM_CLASSES,
                "confusion_matrix": [[1] * NUM_CLASSES for _ in range(NUM_CLASSES)],
                "training_time_min": 1.5,
                "e2e_ms_per_image": 0.8,
                "total_parameters": 1000,
                "max_gpu_memory_mb": 256.0,
                "checkpoint": "best_model.pth",
            }
            (run_dir / "eval_results.json").write_text(json.dumps(ev), encoding="utf-8")

    root_a = tmp_path / "exp_a"
    _make_run(root_a / "s42", seed=42, acc=80.0)
    _make_run(root_a / "s43", seed=43, acc=84.0)
    _make_run(root_a / "incomplete_s44", seed=44, acc=0.0, create_eval=False)

    inv_path = tmp_path / "inv.json"
    inv_path.write_text(json.dumps({
        "runs": [
            {"run_id": "r1_s42", "recipe_id": "r1", "model": "m1", "method": "pretrained", "seed": 42, "data_fraction": 1.0, "status": "ready"},
            {"run_id": "r1_s43", "recipe_id": "r1", "model": "m1", "method": "pretrained", "seed": 43, "data_fraction": 1.0, "status": "ready"},
            {"run_id": "r1_s44", "recipe_id": "r1", "model": "m1", "method": "pretrained", "seed": 44, "data_fraction": 1.0, "status": "ready"},
            {"run_id": "blocked_x", "recipe_id": "rx", "model": None, "status": "blocked_unresolved"},
        ]
    }), encoding="utf-8")

    summary = collect_results([root_a], inventory_path=inv_path)
    assert summary["n_completed"] == 2
    assert summary["n_incomplete"] == 1
    assert summary["n_missing"] == 1
    assert summary["missing_runs"][0]["run_id"] == "r1_s44"
    assert len(summary["aggregated"]) == 1
    agg = summary["aggregated"][0]
    assert agg["n_seeds"] == 2
    assert agg["test_accuracy_mean"] == pytest.approx(82.0)
    assert agg["test_accuracy_std"] == pytest.approx(py_stats.stdev([80.0, 84.0]))

    paths = write_collection_outputs(summary, tmp_path / "collected")
    assert paths["json"].is_file()
    assert paths["per_run_csv"].is_file()
    assert paths["aggregated_csv"].is_file()

    # Collector CLI exits non-zero when --fail-on-incomplete is set and runs are missing.
    assert collect_cli.main([
        "--results-dirs", str(root_a),
        "--out-dir", str(tmp_path / "collected_cli"),
        "--inventory", str(inv_path),
        "--fail-on-incomplete",
    ]) == 1

    # Duplicate (group, seed) in another directory must fail loudly!
    dup_root = tmp_path / "exp_dup"
    _make_run(dup_root / "dup_s42", seed=42, acc=81.0)
    with pytest.raises(DuplicateRunError, match="Duplicate completed run"):
        collect_results([root_a, dup_root])


def test_stamp_inventory_and_slurm_template_hygiene(tmp_path: Path):
    data_root = _build_tiny_dataset(tmp_path)
    assert (data_root / COMPLETION_MARKER_NAME).is_file()

    repo_root = Path(__file__).resolve().parent.parent
    inv_in = repo_root / "configs" / "experiment_inventory.json"
    inv_out = tmp_path / "stamped.json"
    assert stamp_cli.main([
        "--data-root", str(data_root),
        "--inventory", str(inv_in),
        "--out-json", str(inv_out),
    ]) == 0

    stamped = json.loads(inv_out.read_text(encoding="utf-8"))
    assert stamped["dataset_fingerprint"] is not None
    assert stamped["runs"][0]["dataset_fingerprint"] == stamped["dataset_fingerprint"]

    # Ensure zero hardcoded personal paths or account IDs in Slurm templates.
    forbidden = ("/Users/", "/users/", "/home/", "#SBATCH --account", "@login.")
    slurm_dir = repo_root / "slurm"
    slurm_files = sorted(slurm_dir.glob("*.slurm"))
    assert len(slurm_files) >= 3
    for sf in slurm_files:
        text = sf.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in text, f"Forbidden hardcoded string {bad!r} found in {sf.name}"
