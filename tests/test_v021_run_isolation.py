"""Regression tests for v0.2.1 run-directory isolation, locking, atomic I/O, and verification."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import List

import pytest

from livecell_classification.collector import DuplicateRunError, collect_results
from livecell_classification.config import NUM_CLASSES
from livecell_classification.dataset.builder import build_verified_dataset
from livecell_classification.dataset.manifest import sha256_file
from livecell_classification.run_io import (
    RESUME_STATE_FILENAME,
    RUN_COMPLETE_FILENAME,
    RUN_CONFIG_FILENAME,
    RUN_LOCK_FILENAME,
    ConfigMismatchError,
    RunDirectoryConflictError,
    RunDirectoryReservation,
    build_classification_run_identity,
)
from scripts import evaluate as eval_cli
from scripts import train as train_cli
from tests.test_dataset_m1 import _create_synthetic_livecell_source


def _build_tiny_verified_dataset(tmp_path: Path) -> Path:
    src = _create_synthetic_livecell_source(tmp_path / "raw")
    data_root = tmp_path / "verified"
    build_verified_dataset(
        annotations_dir=src["annotations_dir"],
        train_val_images_dir=src["train_val_images_dir"],
        test_images_dir=src["test_images_dir"],
        output_dir=data_root,
        check_canonical_counts=False,
    )
    return data_root


def _make_fake_completed_run(
    run_dir: Path,
    *,
    model: str,
    method: str = "pretrained",
    seed: int = 42,
    data_fraction: float = 1.0,
    patch_size_override: int = 0,
    llrd_factor: float | None = 0.85,
    acc: float = 80.0,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best_model.pth"
    ckpt.write_bytes(f"{model}:{patch_size_override}:{llrd_factor}:{seed}".encode("utf-8"))
    ckpt_sha = sha256_file(ckpt)
    run_id, fp, _ = build_classification_run_identity(
        model_name=model,
        method=method,
        run_seed=seed,
        subset_seed=123,
        data_fraction=data_fraction,
        img_size=224,
        patch_size_override=patch_size_override,
        llrd_factor=llrd_factor if llrd_factor is not None else 1.0,
    )
    meta = {
        "run_id": run_id,
        "config_fingerprint": fp,
        "recipe_id": "test_recipe",
        "model": model,
        "method": method,
        "probe_mode": "full",
        "img_size": 224,
        "patch_size_override": patch_size_override,
        "llrd_factor": llrd_factor if method == "pretrained" else None,
        "run_seed": seed,
        "data_fraction": data_fraction,
        "subset_seed": 123,
        "preprocessing_mode": "legacy_stretch",
        "dataset_fingerprint": "fp_synth",
        "checkpoint": "best_model.pth",
        "checkpoint_sha256": ckpt_sha,
        "git_commit": "deadbeef",
    }
    (run_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ev = {
        **meta,
        "test_accuracy": acc,
        "macro_f1": acc - 1.0,
        "balanced_accuracy": acc - 0.5,
        "ece": 1.2,
        "per_class_recall": [acc] * NUM_CLASSES,
        "confusion_matrix": [[1] * NUM_CLASSES for _ in range(NUM_CLASSES)],
        "training_time_min": 0.5,
        "e2e_ms_per_image": 0.4,
        "total_parameters": 12345,
        "max_gpu_memory_mb": 128.0,
    }
    (run_dir / "eval_results.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")


def test_different_architectures_same_seed_method_fraction_isolated(tmp_path: Path) -> None:
    data_root = _build_tiny_verified_dataset(tmp_path)
    shared_out = tmp_path / "shared_outputs"

    for model in ("custom_cnn", "resnet2"):
        train_cli.main([
            "--phase", "both",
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
            "--output-dir", str(shared_out),
        ])

    eval_files = sorted((shared_out / "reruns").rglob("eval_results.json"))
    assert len(eval_files) == 2
    assert len({p.parent for p in eval_files}) == 2

    recorded_models = set()
    for ef in eval_files:
        ev = json.loads(ef.read_text(encoding="utf-8"))
        recorded_models.add(ev["model"])
        assert (ef.parent / RUN_COMPLETE_FILENAME).is_file()
        assert (ef.parent / RUN_CONFIG_FILENAME).is_file()
        assert not (ef.parent / RUN_LOCK_FILENAME).exists()
        assert ev["checkpoint_sha256"] == sha256_file(ef.parent / "best_model.pth")
    assert recorded_models == {"custom_cnn", "resnet2"}

    csvs = sorted((shared_out / "reruns").glob("*_results_*.csv"))
    assert len(csvs) == 2


def test_eva02_p8_vs_p14_and_llrd_factor_isolation(tmp_path: Path) -> None:
    eva_p14_id, eva_p14_fp, _ = build_classification_run_identity(
        model_name="eva02_base_patch14_224.mim_in22k",
        method="pretrained",
        run_seed=42,
        subset_seed=123,
        data_fraction=1.0,
        img_size=224,
        patch_size_override=0,
        llrd_factor=0.85,
    )
    eva_p8_id, eva_p8_fp, _ = build_classification_run_identity(
        model_name="eva02_base_patch14_224.mim_in22k",
        method="pretrained",
        run_seed=42,
        subset_seed=123,
        data_fraction=1.0,
        img_size=224,
        patch_size_override=8,
        llrd_factor=0.85,
    )
    eva_llrd75_id, eva_llrd75_fp, _ = build_classification_run_identity(
        model_name="eva02_base_patch14_224.mim_in22k",
        method="pretrained",
        run_seed=42,
        subset_seed=123,
        data_fraction=1.0,
        img_size=224,
        patch_size_override=0,
        llrd_factor=0.75,
    )
    assert len({eva_p14_id, eva_p8_id, eva_llrd75_id}) == 3
    assert len({eva_p14_fp, eva_p8_fp, eva_llrd75_fp}) == 3
    assert "_p14_" not in eva_p14_id and "_pdef_" in eva_p14_id
    assert "_p8_" in eva_p8_id
    assert "_llrd0p75_" in eva_llrd75_id

    # Collector must keep P8, P14, and different LLRD factors as separate groups (no false DuplicateRunError).
    results_root = tmp_path / "collected_sources"
    _make_fake_completed_run(
        results_root / eva_p14_id,
        model="eva02_base_patch14_224.mim_in22k",
        patch_size_override=0,
        llrd_factor=0.85,
        acc=81.0,
    )
    _make_fake_completed_run(
        results_root / eva_p8_id,
        model="eva02_base_patch14_224.mim_in22k",
        patch_size_override=8,
        llrd_factor=0.85,
        acc=83.0,
    )
    _make_fake_completed_run(
        results_root / eva_llrd75_id,
        model="eva02_base_patch14_224.mim_in22k",
        patch_size_override=0,
        llrd_factor=0.75,
        acc=79.5,
    )
    summary = collect_results([results_root])
    assert summary["n_completed"] == 3
    assert len(summary["aggregated"]) == 3

    # Real CLI run-dir separation for two different LLRD factors on identical model/seed/method/fraction.
    data_root = _build_tiny_verified_dataset(tmp_path)
    llrd_out = tmp_path / "llrd_out"
    for llrd in ("0.75", "0.95"):
        train_cli.main([
            "--phase", "both",
            "--model", "custom_cnn",
            "--methods", "pretrained",
            "--llrd-factor", llrd,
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
            "--output-dir", str(llrd_out),
        ])
    llrd_evals = sorted((llrd_out / "reruns").rglob("eval_results.json"))
    assert len(llrd_evals) == 2
    assert {json.loads(p.read_text())["llrd_factor"] for p in llrd_evals} == {0.75, 0.95}


def test_concurrent_reservation_and_accidental_overwrite_refused(tmp_path: Path) -> None:
    run_dir = tmp_path / "same_run"
    barrier = threading.Barrier(2)
    outcomes: List[str] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        try:
            with RunDirectoryReservation(
                run_dir,
                run_id="demo_run",
                config_fingerprint="abc123",
                config_payload={"model_name": "custom_cnn"},
            ) as res:
                import time
                time.sleep(0.05)
                res.mark_complete()
            with lock:
                outcomes.append("ok")
        except RunDirectoryConflictError:
            with lock:
                outcomes.append("conflict")

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert sorted(outcomes) == ["conflict", "ok"]
    assert not (run_dir / RUN_LOCK_FILENAME).exists()
    assert (run_dir / RUN_COMPLETE_FILENAME).is_file()

    # Subsequent CLI run targeting same config must refuse overwrite unless --overwrite is passed.
    data_root = _build_tiny_verified_dataset(tmp_path)
    out_root = tmp_path / "overwrite_test"
    base_args = [
        "--phase", "train",
        "--model", "custom_cnn",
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
    ]
    train_cli.main(base_args)
    run_dir_cli = next((out_root / "reruns").rglob("train_meta.json")).parent
    orig_sha = sha256_file(run_dir_cli / "best_model.pth")

    with pytest.raises(RunDirectoryConflictError, match="Refusing to overwrite"):
        train_cli.main(base_args)
    assert sha256_file(run_dir_cli / "best_model.pth") == orig_sha

    # Explicit --overwrite succeeds.
    train_cli.main([*base_args, "--overwrite"])
    assert (run_dir_cli / RUN_COMPLETE_FILENAME).is_file()


def test_resume_rejects_incompatible_config_and_resumes_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = _build_tiny_verified_dataset(tmp_path)
    out_root = tmp_path / "resume_out"

    from livecell_classification import training as cls_training

    real_train_one_epoch = cls_training.train_one_epoch
    calls = {"n": 0}

    def interrupt_on_second_epoch(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("Simulated Slurm preemption")
        return real_train_one_epoch(*args, **kwargs)

    monkeypatch.setattr(cls_training, "train_one_epoch", interrupt_on_second_epoch)

    common_args = [
        "--phase", "train",
        "--model", "custom_cnn",
        "--methods", "scratch",
        "--seeds", "42",
        "--data-fractions", "1.0",
        "--epochs", "2",
        "--no-early-stopping",
        "--batch-size", "16",
        "--effective-batch-size", "16",
        "--img-size", "32",
        "--num-workers", "0",
        "--amp", "0",
        "--do-timing", "0",
        "--data-root", str(data_root),
        "--output-dir", str(out_root),
    ]

    with pytest.raises(RuntimeError, match="Simulated Slurm preemption"):
        train_cli.main(common_args)

    resume_files = list((out_root / "reruns").rglob(RESUME_STATE_FILENAME))
    assert len(resume_files) == 1
    run_dir = resume_files[0].parent
    assert not (run_dir / RUN_COMPLETE_FILENAME).exists()
    assert not (run_dir / RUN_LOCK_FILENAME).exists()

    monkeypatch.setattr(cls_training, "train_one_epoch", real_train_one_epoch)

    # Mismatched LR or hyperparameter must fail on explicit --resume against this run_dir.
    with pytest.raises(ConfigMismatchError, match="fingerprint mismatch"):
        train_cli.main([
            *common_args,
            "--lr", "5e-4",
            "--run-dir", str(run_dir),
            "--resume",
        ])

    # Matching config resumes cleanly from epoch 2 and marks completion.
    train_cli.main([*common_args, "--run-dir", str(run_dir), "--resume"])
    assert (run_dir / RUN_COMPLETE_FILENAME).is_file()
    assert not (run_dir / RESUME_STATE_FILENAME).exists()
    meta = json.loads((run_dir / "train_meta.json").read_text(encoding="utf-8"))
    assert meta["epochs_completed"] == 2


def test_eval_verifies_architecture_patch_size_lock_and_sha256(tmp_path: Path) -> None:
    data_root = _build_tiny_verified_dataset(tmp_path)
    out_root = tmp_path / "eval_verify"

    train_cli.main([
        "--phase", "train",
        "--model", "custom_cnn",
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
    run_dir = next((out_root / "reruns").rglob("train_meta.json")).parent

    # Mismatched model architecture fails pre-load verification.
    assert eval_cli.main([
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--model", "resnet2",
        "--amp", "0",
        "--num-workers", "0",
    ]) == 1

    # Mismatched patch_size_override fails pre-load verification.
    assert eval_cli.main([
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--patch-size-override", "8",
        "--amp", "0",
        "--num-workers", "0",
    ]) == 1

    # Active lock refuses evaluation.
    lock_file = run_dir / RUN_LOCK_FILENAME
    lock_file.write_text("{\"pid\": 99999}\n", encoding="utf-8")
    assert eval_cli.main([
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--amp", "0",
        "--num-workers", "0",
    ]) == 1
    lock_file.unlink()

    # Tampered checkpoint SHA-256 refuses evaluation before loading weights.
    ckpt_path = run_dir / "best_model.pth"
    orig_bytes = ckpt_path.read_bytes()
    ckpt_path.write_bytes(b"corrupted_checkpoint")
    assert eval_cli.main([
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--amp", "0",
        "--num-workers", "0",
    ]) == 1
    ckpt_path.write_bytes(orig_bytes)

    # Unmodified checkpoint passes cleanly.
    assert eval_cli.main([
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--amp", "0",
        "--num-workers", "0",
    ]) == 0


def test_collector_skips_active_locked_run_and_rejects_true_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _make_fake_completed_run(root / "run_a", model="custom_cnn", method="scratch", seed=42, llrd_factor=None, acc=80.0)
    _make_fake_completed_run(root / "run_b", model="custom_cnn", method="scratch", seed=43, llrd_factor=None, acc=82.0)

    locked_dir = root / "in_progress"
    locked_dir.mkdir(parents=True, exist_ok=True)
    (locked_dir / RUN_LOCK_FILENAME).write_text("{\"pid\": 123}\n", encoding="utf-8")

    summary = collect_results([root])
    assert summary["n_completed"] == 2
    assert summary["n_incomplete"] == 1
    assert summary["incomplete_runs"][0]["reason"] == "active_run_lock"

    # Identical (config, seed) across two directories still fails as a true duplicate.
    _make_fake_completed_run(root / "dup_a", model="custom_cnn", method="scratch", seed=42, llrd_factor=None, acc=80.0)
    with pytest.raises(DuplicateRunError, match="Duplicate completed run"):
        collect_results([root])
