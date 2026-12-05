#!/usr/bin/env python3
"""Unified training and evaluation CLI for the LIVECell classification benchmark.

Supports:
- Verified manifest datasets via ``--data-root`` (with completion marker checks)
  as well as legacy ``--cache-dir`` sample lists.
- Historical experimental recipes recovered from ARCHIE via ``--recipe`` / ``--list-recipes``.
- Three explicit preprocessing modes (``legacy_stretch`` default, ``fixed_scale_pad``,
  ``aspect_ratio_pad``).
- Local pretrained / DINOv3 ViT-L/16 PhaseDINO checkpoints (``--pretrained-weights``,
  ``--probe-mode full|linear``).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np
import torch

from livecell_classification.config import CELL_TYPES, DEFAULT_SUBSET_SEED
from livecell_classification.data import (
    NORM_PRESETS,
    PREPROCESSING_MODES,
    HDF5CellDataset,
    load_manifest_samples,
    load_sample_lists,
    make_eval_transform,
    resolve_normalization,
)
from livecell_classification.dataset.manifest import load_dataset_metadata
from livecell_classification.evaluation import evaluate, export_predictions_parquet
from livecell_classification.models import PROBE_MODES, create_model
from livecell_classification.recipes import get_recipe, list_recipes
from livecell_classification.run_io import (
    atomic_write_json,
    build_classification_run_identity,
    compute_config_fingerprint,
    verify_run_for_eval,
)
from livecell_classification.system import get_git_provenance, log_system_spec
from livecell_classification.timing import benchmark_e2e_eval, benchmark_gpu_forward
from livecell_classification.training import _resolve_ref_canvas_size, run_train
from livecell_classification.utils import save_results_csv, set_seeds


def select_amp_dtype(prefer_bf16: bool = True) -> torch.dtype:
    if prefer_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        print("[AMP] Using bfloat16")
        return torch.bfloat16
    print("[AMP] Using float16")
    return torch.float16


def _load_verified_teacher_preds(
    *,
    teacher_path: Path,
    expected_sample_ids: Optional[Sequence[str]],
    expected_n: int,
    expected_split_fp: Optional[str],
) -> Optional[np.ndarray]:
    if not teacher_path.is_file():
        return None
    with h5py.File(teacher_path, "r") as hf:
        preds = hf["predictions"][:]
        if len(preds) != expected_n:
            raise ValueError(
                f"Teacher predictions length mismatch in {teacher_path}: "
                f"got {len(preds)}, expected {expected_n}"
            )
        if expected_split_fp is not None and "split_fingerprint" in hf.attrs:
            cached_fp = str(hf.attrs["split_fingerprint"])
            if cached_fp != expected_split_fp:
                raise ValueError(
                    f"Teacher cache split_fingerprint mismatch in {teacher_path}: "
                    f"cache={cached_fp} vs test={expected_split_fp}"
                )
        if expected_sample_ids is not None and "sample_ids" in hf:
            cached_ids = [
                v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)
                for v in hf["sample_ids"][:]
            ]
            if cached_ids != list(expected_sample_ids):
                raise ValueError(
                    f"Teacher cache sample_ids ordering mismatch in {teacher_path}"
                )
    return preds


def run_eval(
    *,
    model_name: str,
    out_dir: str,
    data_root: Optional[str],
    cache_dir: Optional[str],
    img_size: int,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    do_timing: bool,
    timing_batch_sizes: list[int],
    timing_warmup: int,
    timing_num_blocks: int,
    timing_iters_per_block: int,
    e2e_warmup_batches: int,
    e2e_max_timed_batches: int,
    checkpoint_name: str = "best_model.pth",
    teacher_logits_test: Optional[str] = None,
    preprocessing_mode: Optional[str] = None,
    ref_canvas_size: Optional[float] = None,
    norm_preset: Optional[str] = None,
    norm_mean: Optional[Sequence[float]] = None,
    norm_std: Optional[Sequence[float]] = None,
    global_pool: Optional[str] = None,
    patch_size_override: Optional[int] = None,
    expected_run_id: Optional[str] = None,
    expected_config_fingerprint: Optional[str] = None,
    save_predictions: bool = False,
) -> dict | None:
    """Verify checkpoint & run identity, evaluate on test split, time, and save results JSON."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")
    pin_mem = device.type == "cuda"

    train_meta, preverified_ckpt_sha = verify_run_for_eval(
        out_dir,
        checkpoint_name=checkpoint_name,
        expected_model=model_name,
        expected_img_size=img_size,
        expected_patch_size_override=patch_size_override,
        expected_global_pool=global_pool,
        expected_run_id=expected_run_id,
        expected_config_fingerprint=expected_config_fingerprint,
    )
    weights_path = os.path.join(out_dir, checkpoint_name)

    eff_global_pool = global_pool if global_pool is not None else train_meta.get("global_pool")
    eff_patch_override = (
        int(patch_size_override)
        if patch_size_override is not None
        else int(train_meta.get("patch_size_override") or 0)
    )
    eff_preproc = preprocessing_mode or train_meta.get("preprocessing_mode", "legacy_stretch")
    eff_ref_size = ref_canvas_size if ref_canvas_size is not None else train_meta.get("ref_canvas_size")
    if eff_preproc == "fixed_scale_pad" and eff_ref_size is None and data_root is not None:
        eff_ref_size = float(load_dataset_metadata(data_root)["train_crop_size_stats"]["max_side_p99"])

    if norm_mean is not None and norm_std is not None:
        eff_mean, eff_std = list(norm_mean), list(norm_std)
    elif norm_preset is not None:
        eff_mean, eff_std = resolve_normalization(norm_preset)
    elif train_meta.get("norm_mean") and train_meta.get("norm_std"):
        eff_mean, eff_std = train_meta["norm_mean"], train_meta["norm_std"]
    else:
        eff_mean, eff_std = resolve_normalization(train_meta.get("norm_preset", "half"))

    match_tmax = bool(train_meta.get("eval_match_teacher_max_interp", False))
    eval_teacher_max = bool(train_meta.get("teacher_max", False)) if match_tmax else False

    model = create_model(
        model_name,
        pretrained=False,
        img_size=img_size,
        global_pool=eff_global_pool,
        patch_size_override=eff_patch_override,
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())

    test_sample_ids: Optional[List[str]] = None
    test_source_images: Optional[List[str]] = None
    test_split_fp: Optional[str] = None
    dataset_fp: Optional[str] = None
    if data_root is not None:
        test_data = load_manifest_samples(data_root, "test")
        test_samples = test_data.samples
        test_sample_ids = test_data.sample_ids
        test_source_images = test_data.source_images
        test_split_fp = test_data.split_fingerprint
        dataset_fp = test_data.dataset_fingerprint
    elif cache_dir is not None:
        splits = load_sample_lists(os.path.join(cache_dir, "sample_lists.pkl"))
        test_samples = splits["test_samples"]
    else:
        raise ValueError("Either data_root or cache_dir must be provided to run_eval.")

    teacher_preds = None
    teacher_path = (
        Path(teacher_logits_test)
        if teacher_logits_test
        else (Path(cache_dir) / "teacher_logits_test.h5" if cache_dir else None)
    )
    if teacher_path is not None:
        teacher_preds = _load_verified_teacher_preds(
            teacher_path=teacher_path,
            expected_sample_ids=test_sample_ids,
            expected_n=len(test_samples),
            expected_split_fp=test_split_fp,
        )

    eval_tf = make_eval_transform(
        img_size,
        teacher_max=eval_teacher_max,
        preprocessing_mode=eff_preproc,
        ref_canvas_size=eff_ref_size,
        norm_mean=eff_mean,
        norm_std=eff_std,
    )
    test_ds = HDF5CellDataset(test_samples, eval_tf)
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(num_workers, 2),
        pin_memory=pin_mem,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    metrics = evaluate(
        model,
        test_loader,
        device,
        amp_enabled,
        amp_dtype,
        teacher_preds,
        return_predictions=bool(save_predictions),
    )
    max_mem = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if torch.cuda.is_available()
        else None
    )

    print(f"[Eval] acc={metrics['accuracy']:.2f}% f1={metrics['macro_f1']:.2f}%")

    test_ds.close()
    del test_loader, test_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gpu_only = None
    e2e = None
    if do_timing and torch.cuda.is_available():
        gpu_only = benchmark_gpu_forward(
            model,
            device,
            input_shape=(3, img_size, img_size),
            batch_sizes=tuple(timing_batch_sizes),
            warmup=timing_warmup,
            num_blocks=timing_num_blocks,
            iters_per_block=timing_iters_per_block,
            use_amp=amp_enabled,
            amp_dtype=amp_dtype,
        )
        test_ds_t = HDF5CellDataset(test_samples, eval_tf)
        loader_t = torch.utils.data.DataLoader(
            test_ds_t,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(num_workers, 2),
            pin_memory=pin_mem,
        )
        e2e = benchmark_e2e_eval(
            model,
            loader_t,
            device,
            warmup_batches=e2e_warmup_batches,
            max_timed_batches=e2e_max_timed_batches,
            use_amp=amp_enabled,
            amp_dtype=amp_dtype,
        )
        test_ds_t.close()

    ckpt_sha = preverified_ckpt_sha
    ckpt_stem = checkpoint_name.replace("best_model", "").replace(".pth", "").strip("_")
    preds_path_str: Optional[str] = None
    if save_predictions and test_sample_ids is not None and test_source_images is not None:
        pred_fname = (
            f"test_predictions_{ckpt_stem}.parquet" if ckpt_stem else "test_predictions.parquet"
        )
        preds_out = export_predictions_parquet(
            Path(out_dir) / pred_fname,
            sample_ids=test_sample_ids,
            source_images=test_source_images,
            labels=metrics["labels"],
            predictions=metrics["predictions"],
            probabilities=metrics["probabilities"],
            metadata={
                "model": model_name,
                "checkpoint": checkpoint_name,
                "checkpoint_sha256": ckpt_sha,
                "dataset_fingerprint": dataset_fp,
                "split_fingerprint": test_split_fp,
            },
        )
        preds_path_str = str(preds_out)

    result = {
        **train_meta,
        "test_accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "ece": metrics["ece"],
        "agreement_with_teacher": metrics["agreement_with_teacher"],
        "e2e_ms_per_image": e2e["e2e_ms_per_image"] if e2e else None,
        "e2e_img_per_s": e2e["e2e_img_per_s"] if e2e else None,
        "e2e_timed_images": e2e["e2e_timed_images"] if e2e else None,
        "gpu_only_timing": gpu_only,
        "total_parameters": total_params,
        "max_gpu_memory_mb": max_mem,
        "per_class_recall": metrics["per_class_recall"].tolist(),
        "confusion_matrix": metrics["confusion_matrix"],
        "checkpoint": checkpoint_name,
        "checkpoint_sha256": ckpt_sha,
        "eval_preprocessing_mode": eff_preproc,
        "eval_ref_canvas_size": eff_ref_size,
        "eval_dataset_fingerprint": dataset_fp,
        "eval_split_fingerprint": test_split_fp,
        "predictions_parquet": preds_path_str,
        **get_git_provenance(),
    }

    fname = f"eval_results_{ckpt_stem}.json" if ckpt_stem else "eval_results.json"
    atomic_write_json(os.path.join(out_dir, fname), result)

    return result


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def _recipe_to_cli_defaults(recipe_entry: Dict[str, Any]) -> Dict[str, Any]:
    cfg = recipe_entry["config"]
    arch = cfg.get("architectural_modifications", {})
    aug = cfg.get("augmentation", {})
    norm = cfg.get("normalization", {})
    opt = cfg.get("optimizer", {})
    llrd = cfg.get("llrd", {})
    sched = cfg.get("scheduler", {})
    prec = cfg.get("precision", {})
    es = cfg.get("early_stopping", {})
    ckpt = cfg.get("checkpoint_selection", {})
    rng = cfg.get("rng_behavior", {})

    defaults: Dict[str, Any] = {
        "model": cfg.get("model_name"),
        "methods": cfg.get("pretrained_methods", ["pretrained", "scratch"]),
        "seeds": cfg.get("seeds", [42, 43]),
        "data_fractions": cfg.get("data_fractions", [0.1, 1.0]),
        "subset_seed": cfg.get("subset_seed", DEFAULT_SUBSET_SEED),
        "img_size": cfg.get("img_size", 224),
        "batch_size": cfg.get("batch_size", 128),
        "effective_batch_size": cfg.get("effective_batch_size", 128),
        "epochs": es.get("epochs", 200),
        "patience": es.get("patience", 15),
        "no_early_stopping": not es.get("enabled", True),
        "early_stop_metric": es.get("metric", "val_loss"),
        "checkpoint_selection": ckpt.get("mode", "dual"),
        "warmup_epochs": sched.get("warmup_epochs", 5),
        "scheduler": sched.get("name", "warmup_cosine"),
        "plateau_factor": sched.get("plateau_factor") or 0.1,
        "plateau_patience": sched.get("plateau_patience") or 3,
        "lr": opt.get("lr", 1e-4),
        "weight_decay": opt.get("weight_decay", 0.0),
        "wd_exclusion_policy": opt.get("wd_exclusion_policy", "default"),
        "llrd_factor": llrd.get("factor", 1.0),
        "llrd_family": llrd.get("family", "auto"),
        "swin_depths": llrd.get("swin_depths") or [2, 2, 18, 2],
        "max_grad_norm": cfg.get("max_grad_norm", 0.0),
        "rot_deg": aug.get("rot_deg", 10),
        "teacher_max": bool(aug.get("teacher_max", False)),
        "drop_path_rate": arch.get("drop_path_rate", 0.0),
        "global_pool": arch.get("global_pool"),
        "patch_size_override": arch.get("patch_size_override", 0),
        "label_smoothing": cfg.get("label_smoothing", 0.0),
        "ema_decay": cfg.get("ema_decay", 0.0),
        "amp": int(bool(prec.get("amp", True))),
        "prefer_bf16": int(bool(prec.get("prefer_bf16", True))),
        "activation_checkpointing": int(bool(prec.get("activation_checkpointing", True))),
        "preprocessing_mode": cfg.get("preprocessing_mode", "legacy_stretch"),
        "norm_preset": norm.get("preset", "half"),
        "seed_per_fraction": bool(rng.get("seed_per_fraction", False)),
        "worker_init_seeding": bool(rng.get("worker_init_seeding", False)),
        "eval_match_teacher_max_interp": bool(rng.get("eval_match_teacher_max_interp", False)),
    }
    return {k: v for k, v in defaults.items() if v is not None}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified training & evaluation for the LIVECell classification benchmark."
    )
    ap.add_argument("--list-recipes", action="store_true", help="List recovered recipes and exit.")
    ap.add_argument("--recipe", type=str, default=None, help="Recipe ID from historical_recipes_inventory.json.")
    ap.add_argument("--allow-unresolved-recipe", action="store_true", help="Allow loading an unresolved recipe.")

    ap.add_argument("--phase", choices=["train", "eval", "both"], default="both")
    ap.add_argument("--model", default=None, help="Model name: 'custom_cnn', 'resnet2', or any timm string.")
    ap.add_argument("--data-root", default=None, help="Verified dataset root (preferred).")
    ap.add_argument("--cache-dir", default=None, help="Legacy sample_lists.pkl directory (fallback).")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--checkpoint", default="best_model.pth", help="Checkpoint filename for eval phase.")
    ap.add_argument("--run-dir", default=None, help="Optional explicit run directory override (single run only).")
    ap.add_argument("--expected-config-fingerprint", default=None, help="Optional expected config_fingerprint for eval verification.")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing/completed run directory.")
    ap.add_argument("--resume", action="store_true", help="Resume an interrupted run after verifying matching config fingerprint.")
    ap.add_argument("--teacher-logits-test", default=None, help="Optional teacher test logits HDF5.")
    ap.add_argument("--save-predictions", action="store_true", help="Export per-sample test predictions Parquet.")

    # Experiment grid
    ap.add_argument("--methods", nargs="+", default=["pretrained", "scratch"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--data-fractions", nargs="+", type=float, default=[0.1, 1.0])
    ap.add_argument("--subset-seed", type=int, default=DEFAULT_SUBSET_SEED)

    # Preprocessing & normalization
    ap.add_argument("--preprocessing-mode", choices=PREPROCESSING_MODES, default="legacy_stretch")
    ap.add_argument("--ref-canvas-size", type=float, default=None)
    ap.add_argument("--norm-preset", choices=tuple(NORM_PRESETS.keys()), default="half")
    ap.add_argument("--norm-mean", nargs=3, type=float, default=None)
    ap.add_argument("--norm-std", nargs=3, type=float, default=None)

    # Local pretrained / PhaseDINO & probing
    ap.add_argument("--pretrained-weights", type=str, default=None)
    ap.add_argument("--checkpoint-key", type=str, default=None)
    ap.add_argument("--checkpoint-branch", choices=["teacher", "student"], default=None)
    ap.add_argument("--probe-mode", choices=PROBE_MODES, default="full")
    ap.add_argument("--global-pool", type=str, default=None)
    ap.add_argument("--patch-size-override", type=int, default=0)

    # Training
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--effective-batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--llrd-factor", type=float, default=1.0)
    ap.add_argument("--llrd-family", choices=["auto", "vit", "dinov3", "swin", "efficientnet", "none"], default="auto")
    ap.add_argument("--wd-exclusion-policy", choices=["none", "default", "vit", "swin", "dinov3", "nigiri", "efficientnet"], default="default")
    ap.add_argument("--swin-depths", nargs="+", type=int, default=[2, 2, 18, 2])
    ap.add_argument("--scheduler", choices=["warmup_cosine", "reduce_on_plateau"], default="warmup_cosine")
    ap.add_argument("--plateau-factor", type=float, default=0.1)
    ap.add_argument("--plateau-patience", type=int, default=3)
    ap.add_argument("--early-stop-metric", choices=["val_loss", "val_acc"], default="val_loss")
    ap.add_argument("--checkpoint-selection", choices=["dual", "val_acc"], default="dual")
    ap.add_argument("--max-grad-norm", type=float, default=0.0)
    ap.add_argument("--rot-deg", type=int, default=10)
    ap.add_argument("--drop-path-rate", type=float, default=0.0)
    ap.add_argument("--no-early-stopping", action="store_true")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--teacher-max", action="store_true")
    ap.add_argument("--seed-per-fraction", action="store_true")
    ap.add_argument("--worker-init-seeding", action="store_true")
    ap.add_argument("--eval-match-teacher-max-interp", action="store_true")

    # AMP / compile
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--prefer-bf16", type=int, default=1)
    ap.add_argument("--activation-checkpointing", type=int, default=1)
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--compile-backend", type=str, default=None)

    # Timing
    ap.add_argument("--do-timing", type=int, default=1)
    ap.add_argument("--timing-batch-sizes", nargs="+", type=int, default=[1, 128])
    ap.add_argument("--timing-warmup", type=int, default=80)
    ap.add_argument("--timing-num-blocks", type=int, default=30)
    ap.add_argument("--timing-iters-per-block", type=int, default=20)
    ap.add_argument("--e2e-warmup-batches", type=int, default=10)
    ap.add_argument("--e2e-max-timed-batches", type=int, default=50)

    return ap


def _flag_passed(raw_argv: Sequence[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(flag + "=") for arg in raw_argv)


def main(argv: Optional[List[str]] = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    pre_ap = argparse.ArgumentParser(add_help=False)
    pre_ap.add_argument("--list-recipes", action="store_true")
    pre_ap.add_argument("--recipe", type=str, default=None)
    pre_ap.add_argument("--allow-unresolved-recipe", action="store_true")
    pre_args, _ = pre_ap.parse_known_args(raw_argv)

    if pre_args.list_recipes:
        print(json.dumps(list_recipes(), indent=2))
        return

    ap = build_parser()
    if pre_args.recipe:
        recipe_entry = get_recipe(
            pre_args.recipe, allow_unresolved=pre_args.allow_unresolved_recipe
        )
        print(
            f"[Recipe] {pre_args.recipe} | status={recipe_entry['verification_status']} | "
            f"source={recipe_entry['source_script']}"
        )
        for note in recipe_entry.get("unresolved_notes", []):
            print(f"[Recipe Note] {note}")
        ap.set_defaults(**_recipe_to_cli_defaults(recipe_entry))

    args = ap.parse_args(raw_argv)

    if not args.model:
        ap.error("--model is required (unless provided by --recipe)")
    if not args.output_dir:
        ap.error("--output-dir is required")
    if not args.data_root and not args.cache_dir:
        ap.error("Provide --data-root (verified dataset) or --cache-dir (legacy sample_lists.pkl)")

    use_amp = bool(args.amp)
    do_timing = bool(args.do_timing)
    act_ckpt = bool(args.activation_checkpointing)
    amp_dtype = select_amp_dtype(bool(args.prefer_bf16)) if use_amp else torch.float32

    if args.overwrite and args.resume:
        ap.error("--overwrite and --resume cannot be used together")
    n_grid = len(args.methods) * len(args.seeds) * len(args.data_fractions)
    if args.run_dir and n_grid != 1:
        ap.error("--run-dir can only be used with a single (method, seed, data_fraction) combination")

    rerun_root = os.path.join(args.output_dir, "reruns")
    os.makedirs(rerun_root, exist_ok=True)

    system_spec: Optional[Dict[str, Any]] = None
    experiment_config: Optional[Dict[str, Any]] = None
    if args.phase in ("train", "both"):
        system_spec = log_system_spec(
            amp_enabled=use_amp,
            amp_dtype=str(amp_dtype),
            torch_compile=bool(args.compile),
            grad_accum_steps=max(1, args.effective_batch_size // args.batch_size),
            llrd_factor=args.llrd_factor,
            activation_checkpointing=act_ckpt,
            recipe_id=args.recipe,
            preprocessing_mode=args.preprocessing_mode,
        )
        experiment_config = {**vars(args), "amp_dtype": str(amp_dtype)}

    resolved_ref = _resolve_ref_canvas_size(
        args.data_root, args.preprocessing_mode, args.ref_canvas_size
    )
    resolved_mean, resolved_std = resolve_normalization(
        args.norm_preset, args.norm_mean, args.norm_std
    )

    all_results = []
    run_fingerprints: List[str] = []

    for method in args.methods:
        for seed in args.seeds:
            if not args.seed_per_fraction:
                set_seeds(seed, deterministic=True)
            for frac in args.data_fractions:
                if args.seed_per_fraction:
                    set_seeds(seed, deterministic=True)

                run_id, config_fp, config_payload = build_classification_run_identity(
                    model_name=args.model,
                    method=method,
                    run_seed=seed,
                    subset_seed=args.subset_seed,
                    data_fraction=frac,
                    img_size=args.img_size,
                    patch_size_override=args.patch_size_override,
                    global_pool=args.global_pool,
                    probe_mode=args.probe_mode,
                    pretrained_weights=args.pretrained_weights,
                    checkpoint_key=args.checkpoint_key,
                    checkpoint_branch=args.checkpoint_branch,
                    llrd_factor=args.llrd_factor,
                    llrd_family=args.llrd_family,
                    swin_depths=args.swin_depths,
                    preprocessing_mode=args.preprocessing_mode,
                    ref_canvas_size=resolved_ref,
                    norm_preset=args.norm_preset,
                    norm_mean=resolved_mean,
                    norm_std=resolved_std,
                    batch_size=args.batch_size,
                    effective_batch_size=args.effective_batch_size,
                    epochs=args.epochs,
                    patience=args.patience,
                    no_early_stopping=args.no_early_stopping,
                    early_stop_metric=args.early_stop_metric,
                    checkpoint_selection=args.checkpoint_selection,
                    warmup_epochs=args.warmup_epochs,
                    scheduler_name=args.scheduler,
                    plateau_factor=args.plateau_factor,
                    plateau_patience=args.plateau_patience,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    wd_exclusion_policy=args.wd_exclusion_policy,
                    max_grad_norm=args.max_grad_norm,
                    rot_deg=args.rot_deg,
                    drop_path_rate=args.drop_path_rate,
                    label_smoothing=args.label_smoothing,
                    ema_decay=args.ema_decay,
                    teacher_max=args.teacher_max,
                    eval_match_teacher_max_interp=args.eval_match_teacher_max_interp,
                    seed_per_fraction=args.seed_per_fraction,
                    worker_init_seeding=args.worker_init_seeding,
                    recipe_id=args.recipe,
                )
                run_fingerprints.append(config_fp)
                run_dir = args.run_dir if args.run_dir else os.path.join(rerun_root, run_id)

                tag = f"{method} | seed={seed} | data={int(frac * 100)}% | run_id={run_id}"
                print(f"\n{'=' * 60}")
                print(f"RUN: {tag} [phase={args.phase}]")
                print(f"DIR: {run_dir}")
                print(f"{'=' * 60}")

                if args.phase in ("train", "both"):
                    run_train(
                        model_name=args.model,
                        method=method,
                        run_seed=seed,
                        subset_seed=args.subset_seed,
                        data_fraction=frac,
                        img_size=args.img_size,
                        batch_size=args.batch_size,
                        effective_batch_size=args.effective_batch_size,
                        num_workers=args.num_workers,
                        epochs=args.epochs,
                        patience=args.patience,
                        warmup_epochs=args.warmup_epochs,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        llrd_factor=args.llrd_factor,
                        max_grad_norm=args.max_grad_norm,
                        rot_deg=args.rot_deg,
                        data_root=args.data_root,
                        cache_dir=args.cache_dir,
                        out_dir=run_dir,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        use_torch_compile=bool(args.compile),
                        torch_compile_backend=args.compile_backend,
                        activation_checkpointing=act_ckpt,
                        drop_path_rate=args.drop_path_rate,
                        no_early_stopping=args.no_early_stopping,
                        label_smoothing=args.label_smoothing,
                        ema_decay=args.ema_decay,
                        teacher_max=args.teacher_max,
                        preprocessing_mode=args.preprocessing_mode,
                        ref_canvas_size=args.ref_canvas_size,
                        norm_preset=args.norm_preset,
                        norm_mean=args.norm_mean,
                        norm_std=args.norm_std,
                        scheduler_name=args.scheduler,
                        plateau_factor=args.plateau_factor,
                        plateau_patience=args.plateau_patience,
                        early_stop_metric=args.early_stop_metric,
                        checkpoint_selection=args.checkpoint_selection,
                        llrd_family=args.llrd_family,
                        wd_exclusion_policy=args.wd_exclusion_policy,
                        swin_depths=args.swin_depths,
                        global_pool=args.global_pool,
                        patch_size_override=args.patch_size_override,
                        pretrained_weights=args.pretrained_weights,
                        checkpoint_key=args.checkpoint_key,
                        checkpoint_branch=args.checkpoint_branch,
                        probe_mode=args.probe_mode,
                        worker_init_seeding=args.worker_init_seeding,
                        recipe_id=args.recipe,
                        eval_match_teacher_max_interp=args.eval_match_teacher_max_interp,
                        overwrite=args.overwrite,
                        resume=args.resume,
                        run_id=run_id,
                        config_fingerprint=config_fp,
                        config_payload=config_payload,
                        system_spec=system_spec,
                        experiment_config=experiment_config,
                    )

                if args.phase == "both":
                    print("\n[Both] Spawning fresh subprocess for eval...")
                    cmd = [
                        sys.executable,
                        __file__,
                        "--phase", "eval",
                        "--model", args.model,
                        "--output-dir", args.output_dir,
                        "--run-dir", run_dir,
                        "--expected-config-fingerprint", config_fp,
                        "--checkpoint", args.checkpoint,
                        "--methods", method,
                        "--seeds", str(seed),
                        "--data-fractions", str(frac),
                        "--subset-seed", str(args.subset_seed),
                        "--img-size", str(args.img_size),
                        "--patch-size-override", str(args.patch_size_override),
                        "--batch-size", str(args.batch_size),
                        "--num-workers", "0",
                        "--amp", str(args.amp),
                        "--prefer-bf16", str(args.prefer_bf16),
                        "--do-timing", str(args.do_timing),
                        "--timing-batch-sizes", *[str(x) for x in args.timing_batch_sizes],
                        "--timing-warmup", str(args.timing_warmup),
                        "--timing-num-blocks", str(args.timing_num_blocks),
                        "--timing-iters-per-block", str(args.timing_iters_per_block),
                        "--e2e-warmup-batches", str(args.e2e_warmup_batches),
                        "--e2e-max-timed-batches", str(args.e2e_max_timed_batches),
                    ]
                    if args.global_pool:
                        cmd.extend(["--global-pool", args.global_pool])
                    if args.preprocessing_mode:
                        cmd.extend(["--preprocessing-mode", args.preprocessing_mode])
                    if args.ref_canvas_size is not None:
                        cmd.extend(["--ref-canvas-size", str(args.ref_canvas_size)])
                    if args.norm_preset:
                        cmd.extend(["--norm-preset", args.norm_preset])
                    if args.data_root:
                        cmd.extend(["--data-root", args.data_root])
                    if args.cache_dir:
                        cmd.extend(["--cache-dir", args.cache_dir])
                    if args.teacher_logits_test:
                        cmd.extend(["--teacher-logits-test", args.teacher_logits_test])
                    if args.save_predictions:
                        cmd.append("--save-predictions")
                    ret = subprocess.run(cmd, check=False)
                    if ret.returncode != 0:
                        raise RuntimeError(
                            f"Evaluation subprocess failed with exit code {ret.returncode} for {run_dir}"
                        )

                if args.phase == "eval":
                    expected_fp = (
                        args.expected_config_fingerprint
                        if args.expected_config_fingerprint is not None
                        else (None if args.run_dir else config_fp)
                    )
                    res = run_eval(
                        model_name=args.model,
                        out_dir=run_dir,
                        data_root=args.data_root,
                        cache_dir=args.cache_dir,
                        img_size=args.img_size,
                        batch_size=args.batch_size,
                        num_workers=args.num_workers,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        do_timing=do_timing,
                        timing_batch_sizes=args.timing_batch_sizes,
                        timing_warmup=args.timing_warmup,
                        timing_num_blocks=args.timing_num_blocks,
                        timing_iters_per_block=args.timing_iters_per_block,
                        e2e_warmup_batches=args.e2e_warmup_batches,
                        e2e_max_timed_batches=args.e2e_max_timed_batches,
                        checkpoint_name=args.checkpoint,
                        teacher_logits_test=args.teacher_logits_test,
                        preprocessing_mode=args.preprocessing_mode if _flag_passed(raw_argv, "--preprocessing-mode") else None,
                        ref_canvas_size=args.ref_canvas_size if _flag_passed(raw_argv, "--ref-canvas-size") else None,
                        norm_preset=args.norm_preset if _flag_passed(raw_argv, "--norm-preset") else None,
                        norm_mean=args.norm_mean,
                        norm_std=args.norm_std,
                        global_pool=args.global_pool if _flag_passed(raw_argv, "--global-pool") else None,
                        patch_size_override=args.patch_size_override if _flag_passed(raw_argv, "--patch-size-override") else None,
                        expected_config_fingerprint=expected_fp,
                        save_predictions=bool(args.save_predictions),
                    )
                    if res:
                        save_results_csv([res], os.path.join(run_dir, "result_summary.csv"), CELL_TYPES, args.batch_size)
                        all_results.append(res)

                if args.phase == "both":
                    ckpt_stem = args.checkpoint.replace("best_model", "").replace(".pth", "").strip("_")
                    fname = f"eval_results_{ckpt_stem}.json" if ckpt_stem else "eval_results.json"
                    eval_json = os.path.join(run_dir, fname)
                    if os.path.exists(eval_json):
                        with open(eval_json, encoding="utf-8") as f:
                            res = json.load(f)
                        if res.get("gpu_only_timing"):
                            res["gpu_only_timing"] = {int(k): v for k, v in res["gpu_only_timing"].items()}
                        save_results_csv([res], os.path.join(run_dir, "result_summary.csv"), CELL_TYPES, args.batch_size)
                        all_results.append(res)
                    else:
                        print(f"  => WARNING: {eval_json} not found")

    if all_results and not args.run_dir:
        short = args.model.split(".")[0].replace("/", "_")
        batch_fp = compute_config_fingerprint({"run_fingerprints": run_fingerprints})
        csv_path = os.path.join(rerun_root, f"{short}_results_{batch_fp[:10]}.csv")
        save_results_csv(all_results, csv_path, CELL_TYPES, args.batch_size)
        print(f"\nResults CSV: {csv_path}")
    elif args.phase == "train":
        print("\nTraining complete. Run --phase eval to generate metrics.")


if __name__ == "__main__":
    main()
