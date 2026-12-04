"""Lightweight results collector with provenance extraction and duplicate rejection.

Works uniformly across both classification (``eval_results.json``) and
distillation (``eval_results.json`` + ``train_meta.json``) run directories.
Computes mean and sample standard deviation (``ddof=1``) across distinct seeds
and explicitly fails on duplicate ``(config_group, run_seed)`` runs.
"""

from __future__ import annotations

import csv
import json
import statistics as stats
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from livecell_classification.config import CELL_TYPES


class DuplicateRunError(ValueError):
    """Raised when multiple completed runs share the same configuration and seed."""


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _first_non_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _run_group_key(rec: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        rec["task_type"],
        rec["recipe_id"],
        rec["model"],
        rec["teacher_name"],
        rec["method"],
        rec["probe_mode"],
        rec["preprocessing_mode"],
        rec["data_fraction"],
        rec["subset_seed"],
        rec["temperature"],
        rec["alpha"],
    )


def _normalize_run_record(run_dir: Path, eval_path: Path, eval_data: Dict[str, Any]) -> Dict[str, Any]:
    train_meta_path = run_dir / "train_meta.json"
    train_meta = _load_json(train_meta_path) if train_meta_path.is_file() else {}

    method = _first_non_none(eval_data.get("method"), train_meta.get("method"), "unknown")
    task_type = "distillation" if method == "offline_distillation" or "teacher" in eval_data else "classification"
    model = _first_non_none(
        eval_data.get("student"),
        eval_data.get("student_model"),
        eval_data.get("model"),
        train_meta.get("student"),
        train_meta.get("model"),
    )
    teacher_name = _first_non_none(eval_data.get("teacher_name"), eval_data.get("teacher"))
    run_seed = int(_first_non_none(eval_data.get("run_seed"), eval_data.get("student_seed"), train_meta.get("run_seed"), -1))
    data_frac = float(_first_non_none(eval_data.get("data_fraction"), train_meta.get("data_fraction"), 1.0))
    subset_seed = int(_first_non_none(eval_data.get("subset_seed"), train_meta.get("subset_seed"), 123))

    return {
        "task_type": task_type,
        "run_dir": str(run_dir),
        "eval_file": eval_path.name,
        "recipe_id": _first_non_none(eval_data.get("recipe_id"), train_meta.get("recipe_id")),
        "model": model,
        "teacher_name": teacher_name,
        "method": method,
        "probe_mode": _first_non_none(eval_data.get("probe_mode"), train_meta.get("probe_mode"), "full"),
        "preprocessing_mode": _first_non_none(
            eval_data.get("eval_preprocessing_mode"),
            eval_data.get("preprocessing_mode"),
            train_meta.get("preprocessing_mode"),
            "legacy_stretch",
        ),
        "data_fraction": data_frac,
        "subset_seed": subset_seed,
        "run_seed": run_seed,
        "temperature": eval_data.get("temperature"),
        "alpha": eval_data.get("alpha"),
        # Metrics
        "test_accuracy": eval_data.get("test_accuracy"),
        "macro_f1": eval_data.get("macro_f1"),
        "balanced_accuracy": eval_data.get("balanced_accuracy"),
        "ece": eval_data.get("ece"),
        "agreement_with_teacher": eval_data.get("agreement_with_teacher"),
        "per_class_recall": eval_data.get("per_class_recall"),
        "confusion_matrix": eval_data.get("confusion_matrix"),
        # Efficiency
        "training_time_min": _first_non_none(
            eval_data.get("training_time_min"), eval_data.get("total_training_time_min")
        ),
        "inference_ms_per_image": _first_non_none(
            eval_data.get("e2e_ms_per_image"), eval_data.get("inference_time_ms")
        ),
        "total_parameters": eval_data.get("total_parameters"),
        "max_gpu_memory_mb": eval_data.get("max_gpu_memory_mb"),
        # Provenance
        "dataset_fingerprint": _first_non_none(
            eval_data.get("eval_dataset_fingerprint"),
            eval_data.get("dataset_fingerprint"),
            train_meta.get("dataset_fingerprint"),
        ),
        "split_fingerprints": _first_non_none(
            eval_data.get("split_fingerprints"), train_meta.get("split_fingerprints")
        ),
        "subset_fingerprint": _first_non_none(
            eval_data.get("subset_fingerprint"), train_meta.get("subset_fingerprint")
        ),
        "checkpoint": _first_non_none(eval_data.get("checkpoint"), "best_model.pth"),
        "checkpoint_sha256": _first_non_none(
            eval_data.get("checkpoint_sha256"), train_meta.get("checkpoint_sha256")
        ),
        "pretrained_weights_sha256": _first_non_none(
            eval_data.get("pretrained_weights_sha256"), train_meta.get("pretrained_weights_sha256")
        ),
        "git_commit": _first_non_none(eval_data.get("git_commit"), train_meta.get("git_commit")),
    }


def _inventory_match_for_record(entry: Mapping[str, Any], rec: Mapping[str, Any]) -> bool:
    if entry.get("recipe_id") is not None and rec.get("recipe_id") is not None:
        if entry["recipe_id"] != rec["recipe_id"]:
            return False
    entry_model = entry.get("model") or entry.get("student_model")
    if entry_model is not None and rec.get("model") is not None:
        if entry_model != rec["model"]:
            return False
    if entry.get("method") is not None and rec.get("method") != entry["method"]:
        return False
    entry_seed = entry.get("seed") if entry.get("seed") is not None else entry.get("student_seed")
    if entry_seed is not None and int(entry_seed) != int(rec["run_seed"]):
        return False
    if entry.get("data_fraction") is not None and abs(float(entry["data_fraction"]) - float(rec["data_fraction"])) > 1e-9:
        return False
    if entry.get("temperature") is not None:
        if rec.get("temperature") is None or abs(float(entry["temperature"]) - float(rec["temperature"])) > 1e-9:
            return False
    return True


def _mean_std_dict(values: Iterable[Any]) -> Tuple[Optional[float], Optional[float]]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None, None
    mean_v = float(stats.mean(clean))
    std_v = float(stats.stdev(clean)) if len(clean) >= 2 else None
    return mean_v, std_v


def collect_results(
    results_dirs: Sequence[str | Path],
    *,
    inventory_path: Optional[str | Path] = None,
    eval_filename: str = "eval_results.json",
) -> Dict[str, Any]:
    """Collect, validate, deduplicate, and aggregate completed run artifacts."""
    candidate_dirs = set()
    for root in results_dirs:
        root_p = Path(root)
        if not root_p.exists():
            continue
        for p in root_p.rglob("train_meta.json"):
            candidate_dirs.add(p.parent.resolve())
        for p in root_p.rglob(eval_filename):
            candidate_dirs.add(p.parent.resolve())

    completed_runs: List[Dict[str, Any]] = []
    incomplete_runs: List[Dict[str, Any]] = []
    seen_keys: Dict[Tuple[Tuple[Any, ...], int], str] = {}

    for run_dir in sorted(candidate_dirs):
        eval_path = run_dir / eval_filename
        train_meta_path = run_dir / "train_meta.json"
        if not eval_path.is_file():
            reason = "missing_eval_results"
            if train_meta_path.is_file() and not (run_dir / "best_model.pth").is_file():
                reason = "missing_checkpoint_and_eval_results"
            incomplete_runs.append({"run_dir": str(run_dir), "reason": reason})
            continue

        eval_data = _load_json(eval_path)
        rec = _normalize_run_record(run_dir, eval_path, eval_data)
        ckpt_file = run_dir / str(rec["checkpoint"])
        if not ckpt_file.is_file():
            incomplete_runs.append({"run_dir": str(run_dir), "reason": f"missing_{ckpt_file.name}"})
            continue

        dedupe_key = (_run_group_key(rec), rec["run_seed"])
        if dedupe_key in seen_keys:
            raise DuplicateRunError(
                f"Duplicate completed run detected for config={dedupe_key[0]} seed={dedupe_key[1]}: "
                f"{seen_keys[dedupe_key]} vs {run_dir}"
            )
        seen_keys[dedupe_key] = str(run_dir)
        completed_runs.append(rec)

    # Aggregate across distinct training seeds per configuration group.
    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for rec in completed_runs:
        grouped.setdefault(_run_group_key(rec), []).append(rec)

    scalar_fields = (
        "test_accuracy",
        "macro_f1",
        "balanced_accuracy",
        "ece",
        "agreement_with_teacher",
        "training_time_min",
        "inference_ms_per_image",
        "total_parameters",
        "max_gpu_memory_mb",
    )

    aggregated: List[Dict[str, Any]] = []
    for gkey, members in grouped.items():
        members_sorted = sorted(members, key=lambda r: r["run_seed"])
        first = members_sorted[0]
        agg: Dict[str, Any] = {
            "task_type": first["task_type"],
            "recipe_id": first["recipe_id"],
            "model": first["model"],
            "teacher_name": first["teacher_name"],
            "method": first["method"],
            "probe_mode": first["probe_mode"],
            "preprocessing_mode": first["preprocessing_mode"],
            "data_fraction": first["data_fraction"],
            "subset_seed": first["subset_seed"],
            "temperature": first["temperature"],
            "alpha": first["alpha"],
            "n_seeds": len(members_sorted),
            "seeds": [m["run_seed"] for m in members_sorted],
            "dataset_fingerprints": sorted({str(m["dataset_fingerprint"]) for m in members_sorted}),
        }
        for sf in scalar_fields:
            mean_v, std_v = _mean_std_dict(m.get(sf) for m in members_sorted)
            agg[f"{sf}_mean"] = mean_v
            agg[f"{sf}_std"] = std_v

        # Per-class recall mean/std
        per_cls_agg: Dict[str, Dict[str, Optional[float]]] = {}
        for idx, ct in enumerate(CELL_TYPES):
            vals = [
                m["per_class_recall"][idx]
                for m in members_sorted
                if isinstance(m.get("per_class_recall"), list) and len(m["per_class_recall"]) > idx
            ]
            cm, cs = _mean_std_dict(vals)
            per_cls_agg[ct] = {"mean": cm, "std": cs}
        agg["per_class_recall"] = per_cls_agg
        aggregated.append(agg)

    missing_runs: List[Dict[str, Any]] = []
    if inventory_path is not None:
        inv = _load_json(Path(inventory_path))
        for entry in inv.get("runs", []):
            if entry.get("status") in {"blocked_unresolved", "optional_template"}:
                continue
            matched = any(_inventory_match_for_record(entry, r) for r in completed_runs)
            if not matched:
                missing_runs.append({
                    "run_id": entry.get("run_id"),
                    "recipe_id": entry.get("recipe_id"),
                    "model": entry.get("model") or entry.get("student_model"),
                    "seed": entry.get("seed") if entry.get("seed") is not None else entry.get("student_seed"),
                    "data_fraction": entry.get("data_fraction"),
                    "temperature": entry.get("temperature"),
                })

    return {
        "n_completed": len(completed_runs),
        "n_incomplete": len(incomplete_runs),
        "n_missing": len(missing_runs),
        "completed_runs": completed_runs,
        "incomplete_runs": incomplete_runs,
        "missing_runs": missing_runs,
        "aggregated": aggregated,
    }


def write_collection_outputs(summary: Dict[str, Any], out_dir: str | Path) -> Dict[str, Path]:
    """Write JSON summary, per-run CSV, and aggregated CSV."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    json_path = dest / "collected_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    per_run_csv = dest / "per_run_results.csv"
    per_run_cols = [
        "task_type", "recipe_id", "model", "teacher_name", "method", "probe_mode",
        "preprocessing_mode", "data_fraction", "subset_seed", "run_seed",
        "temperature", "alpha", "test_accuracy", "macro_f1", "balanced_accuracy",
        "ece", "agreement_with_teacher", "training_time_min", "inference_ms_per_image",
        "total_parameters", "max_gpu_memory_mb", "dataset_fingerprint",
        "subset_fingerprint", "checkpoint_sha256", "pretrained_weights_sha256", "git_commit", "run_dir",
    ] + [f"recall_{ct}" for ct in CELL_TYPES]
    with per_run_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_run_cols)
        w.writeheader()
        for r in summary["completed_runs"]:
            row = {k: r.get(k) for k in per_run_cols}
            recalls = r.get("per_class_recall") or [None] * len(CELL_TYPES)
            for idx, ct in enumerate(CELL_TYPES):
                if idx < len(recalls):
                    row[f"recall_{ct}"] = recalls[idx]
            w.writerow(row)

    agg_csv = dest / "aggregated_results.csv"
    agg_cols = [
        "task_type", "recipe_id", "model", "teacher_name", "method", "probe_mode",
        "preprocessing_mode", "data_fraction", "subset_seed", "temperature", "alpha",
        "n_seeds", "seeds",
        "test_accuracy_mean", "test_accuracy_std",
        "macro_f1_mean", "macro_f1_std",
        "balanced_accuracy_mean", "balanced_accuracy_std",
        "ece_mean", "ece_std",
        "training_time_min_mean", "training_time_min_std",
        "inference_ms_per_image_mean", "inference_ms_per_image_std",
        "total_parameters_mean", "max_gpu_memory_mb_mean",
    ]
    with agg_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=agg_cols)
        w.writeheader()
        for a in summary["aggregated"]:
            row = {k: a.get(k) for k in agg_cols}
            row["seeds"] = ",".join(str(s) for s in a.get("seeds", []))
            w.writerow(row)

    return {"json": json_path, "per_run_csv": per_run_csv, "aggregated_csv": agg_csv}
