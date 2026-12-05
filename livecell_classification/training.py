"""Training loop with gradient accumulation, AMP, EMA, and recipe-faithful checkpointing.

Supports both historical ``legacy_stretch`` reproduction recipes and new
``fixed_scale_pad`` / ``aspect_ratio_pad`` / PhaseDINO evaluations from
verified dataset manifests.
"""

from __future__ import annotations

import math
import os
import random
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from livecell_classification.config import DEFAULT_SUBSET_SEED, NO_DECAY_KEYWORDS
from livecell_classification.data import (
    HDF5CellDataset,
    load_manifest_samples,
    load_sample_lists,
    make_eval_transform,
    make_subset,
    make_train_transform,
    resolve_normalization,
)
from livecell_classification.dataset.manifest import (
    format_fraction_tag,
    load_dataset_metadata,
    sha256_file,
)
from livecell_classification.models import (
    create_model_with_info,
    set_train_mode_for_probe,
)
from livecell_classification.optim import EMA, build_param_groups
from livecell_classification.run_io import (
    RESUME_STATE_FILENAME,
    ConfigMismatchError,
    RunDirectoryReservation,
    atomic_torch_save,
    atomic_write_json,
    build_classification_run_identity,
)
from livecell_classification.system import get_git_provenance


def _worker_init_fn(worker_id: int) -> None:
    base_seed = torch.initial_seed() % 2**32
    np.random.seed(base_seed + worker_id)
    random.seed(base_seed + worker_id)


def _resolve_ref_canvas_size(
    data_root: Optional[str],
    preprocessing_mode: str,
    ref_canvas_size: Optional[float],
) -> Optional[float]:
    if preprocessing_mode != "fixed_scale_pad":
        return ref_canvas_size
    if ref_canvas_size is not None:
        return float(ref_canvas_size)
    if data_root is None:
        raise ValueError(
            "preprocessing_mode='fixed_scale_pad' requires --ref-canvas-size when --data-root is not set"
        )
    meta = load_dataset_metadata(data_root)
    p99 = meta.get("train_crop_size_stats", {}).get("max_side_p99")
    if p99 is None or float(p99) <= 0:
        raise ValueError(
            "train_crop_size_stats.max_side_p99 missing in dataset_manifest.json; "
            "pass --ref-canvas-size explicitly."
        )
    return float(p99)


# ──────────────────────────────────────────────────────────────────────
# Epoch-level functions
# ──────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    *,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
    grad_accum_steps: int = 1,
    max_grad_norm: float = 0.0,
    ema: Optional[EMA] = None,
    probe_mode: str = "full",
) -> float:
    """One training epoch. Returns average loss."""
    set_train_mode_for_probe(model, probe_mode)
    running = 0.0
    n = 0
    optimizer.zero_grad(set_to_none=True)
    amp_enabled = bool(use_amp and device.type == "cuda")

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        ctx = (
            torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype)
            if amp_enabled
            else nullcontext()
        )
        with ctx:
            logits = model(images)
            loss = criterion(logits, labels)
            loss_scaled = loss / grad_accum_steps

        scaler.scale(loss_scaled).backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            if max_grad_norm > 0:
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=max_grad_norm,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        running += loss.item() * images.size(0)
        n += images.size(0)

    return running / max(n, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> tuple[float, float]:
    """Validate. Returns ``(val_loss, val_accuracy_pct)``."""
    model.eval()
    running = 0.0
    correct = total = 0
    amp_enabled = bool(use_amp and device.type == "cuda")

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        ctx = (
            torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype)
            if amp_enabled
            else nullcontext()
        )
        with ctx:
            logits = model(images)
            loss = criterion(logits, labels)
        running += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return running / max(total, 1), (correct / max(total, 1)) * 100.0


# ──────────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────────

def run_train(
    *,
    model_name: str,
    method: str,
    run_seed: int,
    subset_seed: int = DEFAULT_SUBSET_SEED,
    data_fraction: float = 1.0,
    img_size: int = 224,
    batch_size: int = 128,
    effective_batch_size: int = 128,
    num_workers: int = 4,
    epochs: int = 200,
    patience: int = 15,
    warmup_epochs: int = 5,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    llrd_factor: float = 1.0,
    max_grad_norm: float = 0.0,
    rot_deg: int = 10,
    data_root: Optional[str] = None,
    cache_dir: Optional[str] = None,
    out_dir: str,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
    use_torch_compile: bool = False,
    torch_compile_backend: Optional[str] = None,
    activation_checkpointing: bool = True,
    drop_path_rate: float = 0.0,
    no_early_stopping: bool = False,
    label_smoothing: float = 0.0,
    ema_decay: float = 0.0,
    teacher_max: bool = False,
    preprocessing_mode: str = "legacy_stretch",
    ref_canvas_size: Optional[float] = None,
    norm_preset: str = "half",
    norm_mean: Optional[Sequence[float]] = None,
    norm_std: Optional[Sequence[float]] = None,
    scheduler_name: str = "warmup_cosine",
    plateau_factor: float = 0.1,
    plateau_patience: int = 3,
    early_stop_metric: str = "val_loss",
    checkpoint_selection: str = "dual",
    llrd_family: str = "auto",
    wd_exclusion_policy: str = "default",
    swin_depths: Sequence[int] = (2, 2, 18, 2),
    global_pool: Optional[str] = None,
    patch_size_override: int = 0,
    pretrained_weights: Optional[str] = None,
    checkpoint_key: Optional[str] = None,
    checkpoint_branch: Optional[str] = None,
    probe_mode: str = "full",
    worker_init_seeding: bool = False,
    recipe_id: Optional[str] = None,
    eval_match_teacher_max_interp: bool = False,
    overwrite: bool = False,
    resume: bool = False,
    run_id: Optional[str] = None,
    config_fingerprint: Optional[str] = None,
    config_payload: Optional[Dict[str, Any]] = None,
    system_spec: Optional[Dict[str, Any]] = None,
    experiment_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train a model and save checkpoints + provenance metadata."""
    if data_root is None and cache_dir is None:
        raise ValueError("Either data_root or cache_dir must be provided to run_train.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")
    pin_mem = device.type == "cuda"
    grad_accum_steps = max(1, effective_batch_size // batch_size)
    actual_ebs = batch_size * grad_accum_steps

    resolved_ref_size = _resolve_ref_canvas_size(data_root, preprocessing_mode, ref_canvas_size)
    resolved_mean, resolved_std = resolve_normalization(norm_preset, norm_mean, norm_std)

    if run_id is None or config_fingerprint is None or config_payload is None:
        run_id, config_fingerprint, config_payload = build_classification_run_identity(
            model_name=model_name,
            method=method,
            run_seed=run_seed,
            subset_seed=subset_seed,
            data_fraction=data_fraction,
            img_size=img_size,
            patch_size_override=patch_size_override,
            global_pool=global_pool,
            probe_mode=probe_mode,
            pretrained_weights=pretrained_weights,
            checkpoint_key=checkpoint_key,
            checkpoint_branch=checkpoint_branch,
            llrd_factor=llrd_factor,
            llrd_family=llrd_family,
            swin_depths=swin_depths,
            preprocessing_mode=preprocessing_mode,
            ref_canvas_size=resolved_ref_size,
            norm_preset=norm_preset,
            norm_mean=resolved_mean,
            norm_std=resolved_std,
            batch_size=batch_size,
            effective_batch_size=effective_batch_size,
            epochs=epochs,
            patience=patience,
            no_early_stopping=no_early_stopping,
            early_stop_metric=early_stop_metric,
            checkpoint_selection=checkpoint_selection,
            warmup_epochs=warmup_epochs,
            scheduler_name=scheduler_name,
            plateau_factor=plateau_factor,
            plateau_patience=plateau_patience,
            lr=lr,
            weight_decay=weight_decay,
            wd_exclusion_policy=wd_exclusion_policy,
            max_grad_norm=max_grad_norm,
            rot_deg=rot_deg,
            drop_path_rate=drop_path_rate,
            label_smoothing=label_smoothing,
            ema_decay=ema_decay,
            teacher_max=teacher_max,
            eval_match_teacher_max_interp=eval_match_teacher_max_interp,
            worker_init_seeding=worker_init_seeding,
            recipe_id=recipe_id,
        )

    out_path = Path(out_dir)
    with RunDirectoryReservation(
        out_path,
        run_id=run_id,
        config_fingerprint=config_fingerprint,
        config_payload=config_payload,
        overwrite=overwrite,
        resume=resume,
    ) as reservation:
        if system_spec is not None:
            atomic_write_json(out_path / "system_spec.json", system_spec)
        if experiment_config is not None:
            atomic_write_json(out_path / "experiment_config.json", experiment_config)

        print(f"[Train] run_id={run_id} device={device.type} batch={batch_size} accum={grad_accum_steps} effective={actual_ebs}")

        # ── Data ──────────────────────────────────────────────────────
        dataset_fingerprint = None
        split_fingerprints = None
        subset_fingerprint = None

        if data_root is not None:
            subset_pq = None
            if data_fraction < 1.0:
                tag = format_fraction_tag(data_fraction)
                cand = Path(data_root) / "subsets" / f"train_frac{tag}_seed{subset_seed}.parquet"
                if cand.is_file():
                    subset_pq = cand
            train_data = load_manifest_samples(
                data_root,
                "train",
                data_fraction=data_fraction,
                subset_seed=subset_seed,
                subset_parquet_path=subset_pq,
            )
            val_data = load_manifest_samples(data_root, "val")
            train_samples = train_data.samples
            val_samples = val_data.samples
            dataset_fingerprint = train_data.dataset_fingerprint
            split_fingerprints = {
                "train": train_data.split_fingerprint,
                "val": val_data.split_fingerprint,
            }
            subset_fingerprint = train_data.subset_fingerprint
        else:
            assert cache_dir is not None
            splits = load_sample_lists(os.path.join(cache_dir, "sample_lists.pkl"))
            train_samples = make_subset(splits["train_samples"], data_fraction, subset_seed)
            val_samples = splits["val_samples"]

        train_tf = make_train_transform(
            img_size,
            rot_deg,
            teacher_max,
            preprocessing_mode=preprocessing_mode,
            ref_canvas_size=resolved_ref_size,
            norm_mean=resolved_mean,
            norm_std=resolved_std,
        )
        eval_tf = make_eval_transform(
            img_size,
            teacher_max,
            preprocessing_mode=preprocessing_mode,
            ref_canvas_size=resolved_ref_size,
            norm_mean=resolved_mean,
            norm_std=resolved_std,
        )

        g = torch.Generator().manual_seed(run_seed)
        loader_extra: Dict[str, Any] = {}
        if worker_init_seeding:
            loader_extra["worker_init_fn"] = _worker_init_fn

        train_ds = HDF5CellDataset(train_samples, train_tf)
        val_ds = HDF5CellDataset(val_samples, eval_tf)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=(num_workers > 0),
            generator=g,
            **loader_extra,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
            **loader_extra,
        )

        # ── Model ─────────────────────────────────────────────────────
        pretrained = method == "pretrained"
        create_kw: Dict[str, Any] = {
            "img_size": img_size,
            "global_pool": global_pool,
            "patch_size_override": patch_size_override,
            "pretrained_weights": pretrained_weights if pretrained else None,
            "checkpoint_key": checkpoint_key,
            "checkpoint_branch": checkpoint_branch,
            "probe_mode": probe_mode,
        }
        if drop_path_rate > 0:
            create_kw["drop_path_rate"] = drop_path_rate

        model, model_info = create_model_with_info(model_name, pretrained=pretrained, **create_kw)
        model = model.to(device)

        if activation_checkpointing and probe_mode == "full" and hasattr(model, "set_grad_checkpointing"):
            model.set_grad_checkpointing(enable=True)
            print("[Model] Activation checkpointing enabled")

        if use_torch_compile and hasattr(torch, "compile"):
            model = torch.compile(model, backend=torch_compile_backend)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[Model] {model_name}  params={total_params:,} (trainable={trainable_params:,}) "
            f"pretrained={pretrained} probe_mode={probe_mode}"
        )

        # ── Optimiser & Scheduler ─────────────────────────────────────
        criterion = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing if label_smoothing > 0 else 0.0
        )

        param_groups = build_param_groups(
            model,
            model_name=model_name,
            base_lr=lr,
            weight_decay=weight_decay,
            pretrained=pretrained,
            llrd_factor=llrd_factor,
            llrd_family=llrd_family,
            wd_exclusion_policy=wd_exclusion_policy,
            swin_depths=swin_depths,
            probe_mode=probe_mode,
        )
        optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)

        if scheduler_name == "warmup_cosine":
            def lr_lambda(epoch_idx: int) -> float:
                if warmup_epochs > 0 and epoch_idx < warmup_epochs:
                    return float(epoch_idx + 1) / float(warmup_epochs)
                t = (epoch_idx - warmup_epochs) / max(1, epochs - warmup_epochs)
                return 0.5 * (1.0 + math.cos(math.pi * t))

            scheduler: Any = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        elif scheduler_name == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=plateau_factor, patience=plateau_patience
            )
        else:
            raise ValueError(
                f"Unknown scheduler_name={scheduler_name!r}; expected 'warmup_cosine' or 'reduce_on_plateau'"
            )

        use_scaler = amp_enabled and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        ema = EMA(model, decay=ema_decay) if ema_decay > 0 else None

        # ── Training loop ─────────────────────────────────────────────
        if early_stop_metric not in ("val_loss", "val_acc"):
            raise ValueError(f"Unknown early_stop_metric={early_stop_metric!r}")
        if checkpoint_selection not in ("dual", "val_acc"):
            raise ValueError(f"Unknown checkpoint_selection={checkpoint_selection!r}")

        best_val_loss = float("inf")
        best_val_acc = -1.0
        best_epoch_loss = 0
        best_epoch_acc = 0
        trigger = 0
        cumulative_s = 0.0
        time_to_best_s = 0.0
        start_epoch = 0
        last_epoch = -1

        if resume and reservation.resume_state_path is not None and reservation.resume_state_path.is_file():
            resume_state = torch.load(
                reservation.resume_state_path, map_location=device, weights_only=False
            )
            if resume_state.get("config_fingerprint") != config_fingerprint:
                raise ConfigMismatchError(
                    f"Resume checkpoint fingerprint mismatch in {reservation.resume_state_path}: "
                    f"stored={resume_state.get('config_fingerprint')} vs requested={config_fingerprint}"
                )
            model.load_state_dict(resume_state["model_state_dict"])
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
            scheduler.load_state_dict(resume_state["scheduler_state_dict"])
            if "scaler_state_dict" in resume_state and resume_state["scaler_state_dict"] is not None:
                scaler.load_state_dict(resume_state["scaler_state_dict"])
            if ema is not None and resume_state.get("ema_state_dict") is not None:
                ema.load_state_dict(resume_state["ema_state_dict"])
            best_val_loss = float(resume_state["best_val_loss"])
            best_val_acc = float(resume_state["best_val_acc"])
            best_epoch_loss = int(resume_state["best_epoch_loss"])
            best_epoch_acc = int(resume_state["best_epoch_acc"])
            trigger = int(resume_state["trigger"])
            cumulative_s = float(resume_state["cumulative_s"])
            time_to_best_s = float(resume_state["time_to_best_s"])
            start_epoch = int(resume_state["epoch"]) + 1
            last_epoch = int(resume_state["epoch"])
            print(f"[Resume] Restored epoch {start_epoch}/{epochs} from {reservation.resume_state_path.name}")

        t0 = time.time()

        try:
            for epoch in range(start_epoch, epochs):
                last_epoch = epoch
                t_ep = time.time()

                train_loss = train_one_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    device,
                    scaler,
                    use_amp=amp_enabled,
                    amp_dtype=amp_dtype,
                    grad_accum_steps=grad_accum_steps,
                    max_grad_norm=max_grad_norm,
                    ema=ema,
                    probe_mode=probe_mode,
                )
                val_loss, val_acc = validate(
                    model, val_loader, criterion, device, amp_enabled, amp_dtype
                )

                ep_s = time.time() - t_ep
                cumulative_s += ep_s
                current_lr = optimizer.param_groups[0]["lr"]

                print(
                    f"  Epoch {epoch + 1:3d}/{epochs} | "
                    f"train={train_loss:.4f} val={val_loss:.4f} acc={val_acc:.2f}% | "
                    f"lr={current_lr:.2e} | {ep_s:.1f}s"
                )

                improved_loss = val_loss < best_val_loss
                improved_acc = val_acc > best_val_acc

                if improved_loss:
                    best_val_loss = val_loss
                    best_epoch_loss = epoch + 1
                    if checkpoint_selection == "dual":
                        atomic_torch_save(model.state_dict(), out_path / "best_model.pth")
                        time_to_best_s = cumulative_s

                if improved_acc:
                    best_val_acc = val_acc
                    best_epoch_acc = epoch + 1
                    if checkpoint_selection == "dual":
                        atomic_torch_save(model.state_dict(), out_path / "best_model_acc.pth")
                    else:
                        atomic_torch_save(model.state_dict(), out_path / "best_model.pth")
                        time_to_best_s = cumulative_s

                improved = improved_loss if early_stop_metric == "val_loss" else improved_acc
                if improved:
                    trigger = 0
                else:
                    trigger += 1

                if scheduler_name == "reduce_on_plateau":
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

                atomic_torch_save(
                    {
                        "run_id": run_id,
                        "config_fingerprint": config_fingerprint,
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                        "ema_state_dict": ema.state_dict() if ema is not None else None,
                        "best_val_loss": best_val_loss,
                        "best_val_acc": best_val_acc,
                        "best_epoch_loss": best_epoch_loss,
                        "best_epoch_acc": best_epoch_acc,
                        "trigger": trigger,
                        "cumulative_s": cumulative_s,
                        "time_to_best_s": time_to_best_s,
                    },
                    out_path / RESUME_STATE_FILENAME,
                )

                if not no_early_stopping and trigger >= patience:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break
        finally:
            train_ds.close()
            val_ds.close()

        total_min = (time.time() - t0) / 60.0

        if ema is not None:
            atomic_torch_save(ema.state_dict(), out_path / "best_model_ema.pth")

        primary_best_epoch = best_epoch_loss if checkpoint_selection == "dual" else best_epoch_acc
        ckpt_sha_map: Dict[str, str] = {}
        for ckpt_fname in ("best_model.pth", "best_model_acc.pth", "best_model_ema.pth"):
            ckpt_p = out_path / ckpt_fname
            if ckpt_p.is_file():
                ckpt_sha_map[ckpt_fname] = sha256_file(ckpt_p)
        best_ckpt_sha = ckpt_sha_map.get("best_model.pth")
        load_info = model_info.get("checkpoint_load_info") or {}
        git_prov = get_git_provenance()

        # ── Save metadata ─────────────────────────────────────────────
        meta = {
            "run_id": run_id,
            "config_fingerprint": config_fingerprint,
            "recipe_id": recipe_id,
            "model": model_name,
            "method": method,
            "run_seed": run_seed,
            "subset_seed": subset_seed,
            "data_fraction": data_fraction,
            "img_size": img_size,
            "global_pool": global_pool,
            "patch_size_override": patch_size_override,
            "probe_mode": probe_mode,
            "checkpoint_branch": checkpoint_branch,
            "pretrained_weights_sha256": load_info.get("checkpoint_sha256"),
            "pretrained_weights_info": model_info.get("checkpoint_load_info"),
            "checkpoint_sha256": best_ckpt_sha,
            "checkpoint_sha256_map": ckpt_sha_map,
            **git_prov,
            "preprocessing_mode": preprocessing_mode,
            "ref_canvas_size": resolved_ref_size,
            "norm_preset": norm_preset,
            "norm_mean": resolved_mean,
            "norm_std": resolved_std,
            "best_epoch_loss": best_epoch_loss,
            "best_epoch_acc": best_epoch_acc,
            "best_epoch": primary_best_epoch,
            "training_time_min": total_min,
            "time_to_best_epoch_min": time_to_best_s / 60.0,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "grad_accum_steps": grad_accum_steps,
            "effective_batch_size": actual_ebs,
            "lr": lr,
            "llrd_factor": llrd_factor if pretrained else None,
            "llrd_family": llrd_family,
            "wd_exclusion_policy": wd_exclusion_policy,
            "scheduler": scheduler_name,
            "early_stop_metric": early_stop_metric,
            "checkpoint_selection": checkpoint_selection,
            "amp_dtype": str(amp_dtype),
            "activation_checkpointing": activation_checkpointing,
            "max_grad_norm": max_grad_norm,
            "weight_decay": weight_decay,
            "drop_path_rate": drop_path_rate,
            "no_early_stopping": no_early_stopping,
            "epochs_completed": last_epoch + 1,
            "best_val_acc": best_val_acc,
            "best_val_loss": float(best_val_loss),
            "teacher_max": teacher_max,
            "eval_match_teacher_max_interp": eval_match_teacher_max_interp,
            "label_smoothing": label_smoothing,
            "ema_decay": ema_decay if ema is not None else None,
            "worker_init_seeding": worker_init_seeding,
            "dataset_fingerprint": dataset_fingerprint,
            "split_fingerprints": split_fingerprints,
            "subset_fingerprint": subset_fingerprint,
            "no_decay_keywords": list(NO_DECAY_KEYWORDS),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        train_meta_path = atomic_write_json(out_path / "train_meta.json", meta)
        reservation.mark_complete(
            {
                "checkpoint_sha256_map": ckpt_sha_map,
                "train_meta_sha256": sha256_file(train_meta_path),
            }
        )
        (out_path / RESUME_STATE_FILENAME).unlink(missing_ok=True)

        print(
            f"[Train] Done. best_loss@{best_epoch_loss} best_acc@{best_epoch_acc} "
            f"primary={primary_best_epoch} time={total_min:.1f}min"
        )
        return meta
