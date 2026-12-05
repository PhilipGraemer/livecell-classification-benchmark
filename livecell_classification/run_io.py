"""Run-directory isolation, exclusive locking, atomic I/O, and integrity checks.

Shared as the single source of truth across ``livecell-classification`` and
``livecell-distillation`` so concurrent HPC / SLURM jobs cannot overwrite each
other's checkpoints or metadata, and evaluation / resume refuse mismatched
configurations or corrupted weights.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from livecell_classification.dataset.manifest import sha256_file

RUN_LOCK_FILENAME = "_RUN_LOCK.json"
RUN_CONFIG_FILENAME = "run_config.json"
RUN_COMPLETE_FILENAME = "_RUN_COMPLETE.json"
RESUME_STATE_FILENAME = "resume_state.pth"


class RunDirectoryConflictError(FileExistsError):
    """Raised when a run/cache/output target is locked or already exists."""


class ConfigMismatchError(ValueError):
    """Raised when resume, evaluation, or profiling metadata mismatches the config."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonicalize_config(obj: Any) -> Any:
    """Convert nested config values into deterministic JSON-serializable primitives."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [canonicalize_config(v) for v in obj.tolist()]
    if isinstance(obj, torch.dtype):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [canonicalize_config(v) for v in obj]
    if isinstance(obj, set):
        return sorted(canonicalize_config(v) for v in obj)
    if isinstance(obj, Mapping):
        return {
            str(k): canonicalize_config(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    return obj


def compute_config_fingerprint(config: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint over a configuration mapping."""
    payload = json.dumps(
        canonicalize_config(config),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _slug(text: str, max_len: int = 36) -> str:
    out_chars: List[str] = []
    prev_us = False
    for ch in str(text):
        if ch.isalnum() or ch == "-":
            out_chars.append(ch)
            prev_us = False
        elif not prev_us:
            out_chars.append("_")
            prev_us = True
    cleaned = "".join(out_chars).strip("_-")
    if not cleaned:
        cleaned = "run"
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_-")
    return cleaned or "run"


def _fmt_num(val: float) -> str:
    fval = float(val)
    if fval.is_integer():
        return str(int(fval))
    s = f"{fval:g}".replace("-", "m").replace(".", "p")
    return s


def _fmt_frac_pct(frac: float) -> str:
    pct = float(frac) * 100.0
    if abs(pct - round(pct)) < 1e-6:
        return str(int(round(pct)))
    return f"{pct:g}".replace(".", "p")


def _partial_path(dest: Path) -> Path:
    return dest.with_name(f".{dest.name}.{os.getpid()}.partial")


def atomic_write_json(
    path: str | Path,
    payload: Any,
    *,
    sort_keys: bool = False,
) -> Path:
    """Atomically write JSON via a PID-scoped partial file, fsync, and os.replace."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _partial_path(dest)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(
                canonicalize_config(payload) if sort_keys else payload,
                f,
                indent=2,
                sort_keys=sort_keys,
                default=str,
            )
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def atomic_write_csv(
    path: str | Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> Path:
    """Atomically write CSV via a PID-scoped partial file, fsync, and os.replace."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _partial_path(dest)
    try:
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(fieldnames))
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Atomically save a PyTorch checkpoint via a PID-scoped partial file and os.replace."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _partial_path(dest)
    try:
        with tmp.open("wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def build_classification_run_identity(
    *,
    model_name: str,
    method: str,
    run_seed: int,
    subset_seed: int,
    data_fraction: float,
    img_size: int = 224,
    patch_size_override: int = 0,
    global_pool: Optional[str] = None,
    probe_mode: str = "full",
    pretrained_weights: Optional[str | Path] = None,
    checkpoint_key: Optional[str] = None,
    checkpoint_branch: Optional[str] = None,
    llrd_factor: float = 1.0,
    llrd_family: str = "auto",
    swin_depths: Sequence[int] = (2, 2, 18, 2),
    preprocessing_mode: str = "legacy_stretch",
    ref_canvas_size: Optional[float] = None,
    norm_preset: str = "half",
    norm_mean: Optional[Sequence[float]] = None,
    norm_std: Optional[Sequence[float]] = None,
    batch_size: int = 128,
    effective_batch_size: int = 128,
    epochs: int = 200,
    patience: int = 15,
    no_early_stopping: bool = False,
    early_stop_metric: str = "val_loss",
    checkpoint_selection: str = "dual",
    warmup_epochs: int = 5,
    scheduler_name: str = "warmup_cosine",
    plateau_factor: float = 0.1,
    plateau_patience: int = 3,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    wd_exclusion_policy: str = "default",
    max_grad_norm: float = 0.0,
    rot_deg: int | float = 10,
    drop_path_rate: float = 0.0,
    label_smoothing: float = 0.0,
    ema_decay: float = 0.0,
    teacher_max: bool = False,
    eval_match_teacher_max_interp: bool = False,
    seed_per_fraction: bool = False,
    worker_init_seeding: bool = False,
    recipe_id: Optional[str] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """Build a collision-free classification ``(run_id, config_fingerprint, config_payload)``."""
    is_pretrained = str(method) == "pretrained"
    eff_patch = int(patch_size_override or 0)

    pretrained_sha: Optional[str] = None
    if is_pretrained and pretrained_weights is not None:
        pw_path = Path(pretrained_weights)
        if pw_path.is_file():
            pretrained_sha = sha256_file(pw_path)
        else:
            pretrained_sha = str(pretrained_weights)

    include_swin_depths = is_pretrained and (
        str(llrd_family) == "swin" or "swin" in str(model_name).lower()
    )
    config_payload: Dict[str, Any] = {
        "task_type": "classification",
        "recipe_id": recipe_id,
        "model_name": str(model_name),
        "method": str(method),
        "probe_mode": str(probe_mode),
        "pretrained_weights_sha256": pretrained_sha,
        "checkpoint_key": checkpoint_key if is_pretrained else None,
        "checkpoint_branch": checkpoint_branch if is_pretrained else None,
        "img_size": int(img_size),
        "patch_size_override": eff_patch,
        "global_pool": global_pool,
        "llrd_factor": float(llrd_factor) if is_pretrained else None,
        "llrd_family": str(llrd_family) if is_pretrained else None,
        "swin_depths": [int(d) for d in swin_depths] if include_swin_depths else None,
        "preprocessing_mode": str(preprocessing_mode),
        "ref_canvas_size": float(ref_canvas_size) if ref_canvas_size is not None else None,
        "norm_preset": str(norm_preset),
        "norm_mean": [float(v) for v in norm_mean] if norm_mean is not None else None,
        "norm_std": [float(v) for v in norm_std] if norm_std is not None else None,
        "run_seed": int(run_seed),
        "subset_seed": int(subset_seed),
        "data_fraction": float(data_fraction),
        "batch_size": int(batch_size),
        "effective_batch_size": int(effective_batch_size),
        "epochs": int(epochs),
        "patience": int(patience),
        "no_early_stopping": bool(no_early_stopping),
        "early_stop_metric": str(early_stop_metric),
        "checkpoint_selection": str(checkpoint_selection),
        "warmup_epochs": int(warmup_epochs),
        "scheduler": str(scheduler_name),
        "plateau_factor": float(plateau_factor) if scheduler_name == "reduce_on_plateau" else None,
        "plateau_patience": int(plateau_patience) if scheduler_name == "reduce_on_plateau" else None,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "wd_exclusion_policy": str(wd_exclusion_policy),
        "max_grad_norm": float(max_grad_norm),
        "rot_deg": float(rot_deg),
        "drop_path_rate": float(drop_path_rate),
        "label_smoothing": float(label_smoothing),
        "ema_decay": float(ema_decay),
        "teacher_max": bool(teacher_max),
        "eval_match_teacher_max_interp": bool(eval_match_teacher_max_interp),
        "seed_per_fraction": bool(seed_per_fraction),
        "worker_init_seeding": bool(worker_init_seeding),
    }
    fp = compute_config_fingerprint(config_payload)

    model_slug = _slug(model_name, max_len=32)
    method_slug = _slug(method, max_len=14)
    probe_slug = _slug(probe_mode, max_len=10)
    preproc_slug = _slug(preprocessing_mode, max_len=16)
    patch_tok = f"p{eff_patch}" if eff_patch > 0 else "pdef"
    llrd_tok = f"_llrd{_fmt_num(float(llrd_factor))}" if is_pretrained else ""
    pct_tok = _fmt_frac_pct(data_fraction)

    run_id = (
        f"{model_slug}_img{int(img_size)}_{patch_tok}_"
        f"{method_slug}_{probe_slug}{llrd_tok}_{preproc_slug}_"
        f"s{int(run_seed)}_f{pct_tok}_{fp[:10]}"
    )
    return run_id, fp, config_payload


def _extract_teacher_members(logits_meta: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if not logits_meta:
        return []
    members = []
    for entry in logits_meta.get("member_caches", []):
        members.append(
            {
                "teacher_name": entry.get("teacher_name"),
                "teacher_model": entry.get("teacher_model"),
                "teacher_checkpoint_sha256": entry.get("teacher_checkpoint_sha256"),
            }
        )
    members.sort(
        key=lambda m: (
            str(m.get("teacher_model") or ""),
            str(m.get("teacher_checkpoint_sha256") or ""),
            str(m.get("teacher_name") or ""),
        )
    )
    return members


def build_distillation_run_identity(
    *,
    teacher_name: str,
    student_model: str,
    student_pretrained: bool,
    temperature: float,
    alpha: float,
    student_seed: int,
    subset_seed: int,
    data_fraction: float,
    img_size: int = 224,
    preprocessing_mode: str = "legacy_stretch",
    ref_canvas_size: Optional[float] = None,
    norm_preset: str = "half",
    norm_mean: Optional[Sequence[float]] = None,
    norm_std: Optional[Sequence[float]] = None,
    rot_deg: float = 10.0,
    batch_size: int = 128,
    effective_batch_size: int = 128,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.0,
    max_grad_norm: float = 0.0,
    epochs: int = 50,
    warmup_epochs: int = 5,
    patience: int = 5,
    ensemble_mode: str = "raw_logits_mean",
    recipe_id: Optional[str] = None,
    train_logits_meta: Optional[Mapping[str, Any]] = None,
    test_logits_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """Build a collision-free distillation ``(run_id, config_fingerprint, config_payload)``."""
    train_members = _extract_teacher_members(train_logits_meta)
    test_members = _extract_teacher_members(test_logits_meta)
    config_payload: Dict[str, Any] = {
        "task_type": "offline_distillation",
        "recipe_id": recipe_id,
        "teacher_name": str(teacher_name),
        "teacher_members": train_members or test_members,
        "teacher_train_sample_ids_sha256": (
            train_logits_meta.get("sample_ids_sha256") if train_logits_meta else None
        ),
        "teacher_test_sample_ids_sha256": (
            test_logits_meta.get("sample_ids_sha256") if test_logits_meta else None
        ),
        "ensemble_mode": str(ensemble_mode),
        "student_model": str(student_model),
        "student_pretrained": bool(student_pretrained),
        "temperature": float(temperature),
        "alpha": float(alpha),
        "img_size": int(img_size),
        "preprocessing_mode": str(preprocessing_mode),
        "ref_canvas_size": float(ref_canvas_size) if ref_canvas_size is not None else None,
        "norm_preset": str(norm_preset),
        "norm_mean": [float(v) for v in norm_mean] if norm_mean is not None else None,
        "norm_std": [float(v) for v in norm_std] if norm_std is not None else None,
        "rot_deg": float(rot_deg),
        "student_seed": int(student_seed),
        "subset_seed": int(subset_seed),
        "data_fraction": float(data_fraction),
        "batch_size": int(batch_size),
        "effective_batch_size": int(effective_batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "max_grad_norm": float(max_grad_norm),
        "epochs": int(epochs),
        "warmup_epochs": int(warmup_epochs),
        "patience": int(patience),
    }
    fp = compute_config_fingerprint(config_payload)

    teacher_slug = _slug(teacher_name, max_len=24)
    student_slug = _slug(student_model, max_len=24)
    init_slug = "pt" if student_pretrained else "scratch"
    preproc_slug = _slug(preprocessing_mode, max_len=16)
    pct_tok = _fmt_frac_pct(data_fraction)

    run_id = (
        f"{teacher_slug}_to_{student_slug}_{init_slug}_"
        f"T{_fmt_num(float(temperature))}_a{_fmt_num(float(alpha))}_"
        f"{preproc_slug}_s{int(student_seed)}_f{pct_tok}_{fp[:10]}"
    )
    return run_id, fp, config_payload


class ExclusiveFileLock(AbstractContextManager):
    """OS-atomic exclusive lock file using ``O_CREAT | O_EXCL``."""

    def __init__(
        self,
        lock_path: str | Path,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.metadata = dict(metadata) if metadata else {}
        self._acquired = False

    def __enter__(self) -> "ExclusiveFileLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(str(self.lock_path), flags, 0o644)
        except FileExistsError as exc:
            existing = ""
            try:
                existing = self.lock_path.read_text(encoding="utf-8").strip()
            except OSError:
                pass
            detail = f" ({existing})" if existing else ""
            raise RunDirectoryConflictError(
                f"Exclusive lock already held at {self.lock_path}{detail}"
            ) from exc

        try:
            payload = {
                "pid": os.getpid(),
                "hostname": platform.node(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "acquired_at": _now_iso(),
                **self.metadata,
            }
            data = (json.dumps(payload, indent=2, default=str) + "\n").encode("utf-8")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            self._acquired = True
        except Exception:
            self.lock_path.unlink(missing_ok=True)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._acquired:
            self.lock_path.unlink(missing_ok=True)
            self._acquired = False


class RunDirectoryReservation(AbstractContextManager):
    """Exclusive run-directory reservation with overwrite & fingerprint-verified resume."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        run_id: str,
        config_fingerprint: str,
        config_payload: Mapping[str, Any],
        overwrite: bool = False,
        resume: bool = False,
    ) -> None:
        if overwrite and resume:
            raise ValueError("Cannot pass both overwrite=True and resume=True")
        self.run_dir = Path(run_dir)
        self.run_id = str(run_id)
        self.config_fingerprint = str(config_fingerprint)
        self.config_payload = canonicalize_config(config_payload)
        self.overwrite = bool(overwrite)
        self.resume = bool(resume)
        self.resume_state_path: Optional[Path] = None
        self._lock = ExclusiveFileLock(
            self.run_dir / RUN_LOCK_FILENAME,
            metadata={"run_id": self.run_id, "config_fingerprint": self.config_fingerprint},
        )

    def _read_existing_fingerprint(self) -> Tuple[Optional[str], Optional[str], Optional[Path]]:
        for fname in (RUN_CONFIG_FILENAME, "train_meta.json"):
            cand = self.run_dir / fname
            if cand.is_file():
                try:
                    data = json.loads(cand.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ConfigMismatchError(
                        f"Existing metadata {cand} is unreadable/corrupt; cannot safely resume"
                    ) from exc
                return data.get("config_fingerprint"), data.get("run_id"), cand
        return None, None, None

    def __enter__(self) -> "RunDirectoryReservation":
        self._lock.__enter__()
        try:
            complete_marker = self.run_dir / RUN_COMPLETE_FILENAME
            resume_ckpt = self.run_dir / RESUME_STATE_FILENAME
            existing_artifacts = [
                p
                for p in (
                    complete_marker,
                    self.run_dir / "train_meta.json",
                    self.run_dir / "best_model.pth",
                    self.run_dir / "best_model_acc.pth",
                    resume_ckpt,
                )
                if p.exists()
            ]

            if self.resume:
                if complete_marker.is_file():
                    raise RunDirectoryConflictError(
                        f"Run at {self.run_dir} is already complete ({complete_marker.name}); "
                        "pass --overwrite to re-run from scratch."
                    )
                stored_fp, stored_id, source_path = self._read_existing_fingerprint()
                if source_path is not None:
                    if not stored_fp:
                        raise ConfigMismatchError(
                            f"Existing {source_path} lacks config_fingerprint; refusing unsafe --resume."
                        )
                    if stored_fp != self.config_fingerprint:
                        raise ConfigMismatchError(
                            f"Configuration fingerprint mismatch for --resume in {self.run_dir}: "
                            f"stored={stored_fp} (run_id={stored_id}) vs requested={self.config_fingerprint} "
                            f"(run_id={self.run_id})."
                        )
                elif any(
                    (self.run_dir / f).exists()
                    for f in ("best_model.pth", "best_model_acc.pth", RESUME_STATE_FILENAME)
                ):
                    raise ConfigMismatchError(
                        f"Found orphaned checkpoint artifacts in {self.run_dir} without "
                        f"{RUN_CONFIG_FILENAME} or train_meta.json; refusing unsafe --resume."
                    )
                if resume_ckpt.is_file():
                    self.resume_state_path = resume_ckpt
            elif not self.overwrite:
                if existing_artifacts:
                    names = ", ".join(p.name for p in existing_artifacts)
                    raise RunDirectoryConflictError(
                        f"Refusing to overwrite existing run at {self.run_dir} (found: {names}). "
                        "Pass --overwrite to replace or --resume to continue."
                    )
            else:
                # Overwrite requested: clear stale completion/resume markers before training begins.
                complete_marker.unlink(missing_ok=True)
                resume_ckpt.unlink(missing_ok=True)

            atomic_write_json(
                self.run_dir / RUN_CONFIG_FILENAME,
                {
                    "run_id": self.run_id,
                    "config_fingerprint": self.config_fingerprint,
                    "config": self.config_payload,
                    "updated_at": _now_iso(),
                },
                sort_keys=True,
            )
        except Exception:
            self._lock.__exit__(None, None, None)
            raise
        return self

    def mark_complete(self, extra: Optional[Mapping[str, Any]] = None) -> Path:
        """Atomically write ``_RUN_COMPLETE.json`` inside the reserved run directory."""
        payload: Dict[str, Any] = {
            "run_id": self.run_id,
            "config_fingerprint": self.config_fingerprint,
            "completed_at": _now_iso(),
        }
        if extra:
            payload.update(dict(extra))
        return atomic_write_json(self.run_dir / RUN_COMPLETE_FILENAME, payload, sort_keys=True)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._lock.__exit__(exc_type, exc_val, exc_tb)


def verify_run_for_eval(
    run_dir: str | Path,
    *,
    checkpoint_name: str = "best_model.pth",
    expected_model: Optional[str] = None,
    expected_img_size: Optional[int] = None,
    expected_patch_size_override: Optional[int] = None,
    expected_global_pool: Optional[str] = None,
    expected_run_id: Optional[str] = None,
    expected_config_fingerprint: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    """Verify run lock, metadata, architecture identity, and checkpoint SHA-256 before eval."""
    rdir = Path(run_dir)
    lock_path = rdir / RUN_LOCK_FILENAME
    if lock_path.exists():
        raise RunDirectoryConflictError(
            f"Run directory {rdir} currently holds an active lock ({lock_path.name}); "
            "refusing to evaluate an in-progress run."
        )

    meta_path = rdir / "train_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")

    weights_path = rdir / checkpoint_name
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {weights_path}")

    train_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    run_cfg_path = rdir / RUN_CONFIG_FILENAME
    if run_cfg_path.is_file():
        run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))
        if (
            train_meta.get("config_fingerprint")
            and run_cfg.get("config_fingerprint")
            and train_meta["config_fingerprint"] != run_cfg["config_fingerprint"]
        ):
            raise ConfigMismatchError(
                f"config_fingerprint mismatch between train_meta.json ({train_meta['config_fingerprint']}) "
                f"and {RUN_CONFIG_FILENAME} ({run_cfg['config_fingerprint']}) in {rdir}"
            )
        if (
            train_meta.get("run_id")
            and run_cfg.get("run_id")
            and train_meta["run_id"] != run_cfg["run_id"]
        ):
            raise ConfigMismatchError(
                f"run_id mismatch between train_meta.json ({train_meta['run_id']}) "
                f"and {RUN_CONFIG_FILENAME} ({run_cfg['run_id']}) in {rdir}"
            )

    if expected_run_id is not None and train_meta.get("run_id") is not None:
        if train_meta["run_id"] != expected_run_id:
            raise ConfigMismatchError(
                f"Run ID mismatch in {rdir}: train_meta has {train_meta['run_id']!r}, "
                f"expected {expected_run_id!r}"
            )

    if expected_config_fingerprint is not None and train_meta.get("config_fingerprint") is not None:
        if train_meta["config_fingerprint"] != expected_config_fingerprint:
            raise ConfigMismatchError(
                f"Config fingerprint mismatch in {rdir}: train_meta has "
                f"{train_meta['config_fingerprint']!r}, expected {expected_config_fingerprint!r}"
            )

    if expected_model is not None:
        meta_model = train_meta.get("model") or train_meta.get("student") or train_meta.get("student_model")
        if meta_model != expected_model:
            raise ConfigMismatchError(
                f"Checkpoint model mismatch in {rdir}: train_meta recorded {meta_model!r}, "
                f"but evaluation requested {expected_model!r}"
            )

    if expected_img_size is not None and train_meta.get("img_size") is not None:
        if int(train_meta["img_size"]) != int(expected_img_size):
            raise ConfigMismatchError(
                f"Image size mismatch in {rdir}: train_meta recorded {train_meta['img_size']}, "
                f"but evaluation requested {expected_img_size}"
            )

    if expected_patch_size_override is not None:
        meta_patch = int(train_meta.get("patch_size_override") or 0)
        if meta_patch != int(expected_patch_size_override):
            raise ConfigMismatchError(
                f"Patch size override mismatch in {rdir}: train_meta recorded {meta_patch}, "
                f"but evaluation requested {int(expected_patch_size_override)}"
            )

    if expected_global_pool is not None and train_meta.get("global_pool") != expected_global_pool:
        raise ConfigMismatchError(
            f"global_pool mismatch in {rdir}: train_meta recorded {train_meta.get('global_pool')!r}, "
            f"but evaluation requested {expected_global_pool!r}"
        )

    actual_sha = sha256_file(weights_path)
    sha_map = train_meta.get("checkpoint_sha256_map") or {}
    recorded_sha = sha_map.get(checkpoint_name)
    if recorded_sha is None and checkpoint_name == "best_model.pth":
        recorded_sha = train_meta.get("checkpoint_sha256")
    if recorded_sha is not None and recorded_sha != actual_sha:
        raise ConfigMismatchError(
            f"Checkpoint SHA-256 mismatch for {weights_path}: "
            f"recorded={recorded_sha} vs on-disk={actual_sha}"
        )

    return train_meta, actual_sha


__all__ = [
    "RESUME_STATE_FILENAME",
    "RUN_COMPLETE_FILENAME",
    "RUN_CONFIG_FILENAME",
    "RUN_LOCK_FILENAME",
    "ConfigMismatchError",
    "ExclusiveFileLock",
    "RunDirectoryConflictError",
    "RunDirectoryReservation",
    "atomic_torch_save",
    "atomic_write_csv",
    "atomic_write_json",
    "build_classification_run_identity",
    "build_distillation_run_identity",
    "canonicalize_config",
    "compute_config_fingerprint",
    "verify_run_for_eval",
]
