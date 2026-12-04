"""Source-image-clustered paired bootstrap statistical comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import balanced_accuracy_score, f1_score


def load_predictions_parquet(path: str | Path) -> Dict[str, Any]:
    """Load per-sample predictions exported by :func:`export_predictions_parquet`."""
    p = Path(path)
    table = pq.read_table(str(p))
    prob_cols = [c for c in table.column_names if c.startswith("prob_")]
    prob_cols.sort(key=lambda name: int(name.split("_", 1)[1]))
    probs = (
        np.column_stack([table[c].to_numpy(zero_copy_only=False) for c in prob_cols]).astype(np.float32)
        if prob_cols
        else np.empty((table.num_rows, 0), dtype=np.float32)
    )
    raw_meta = (table.schema.metadata or {}).get(b"livecell_predictions_meta")
    meta = json.loads(raw_meta.decode("utf-8")) if raw_meta else {}
    return {
        "path": str(p),
        "sample_ids": table["sample_id"].to_pylist(),
        "source_images": table["source_image"].to_pylist(),
        "labels": table["label"].to_numpy(zero_copy_only=False).astype(np.int64),
        "predictions": table["prediction"].to_numpy(zero_copy_only=False).astype(np.int64),
        "probabilities": probs,
        "metadata": meta,
    }


def _compute_metrics_pct(labels: np.ndarray, preds: np.ndarray, present_labels: List[int]) -> Dict[str, float]:
    acc = float((labels == preds).mean() * 100.0)
    macro_f1 = float(
        f1_score(labels, preds, labels=present_labels, average="macro", zero_division=0) * 100.0
    )
    bal_acc = float(balanced_accuracy_score(labels, preds) * 100.0)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
    }


def clustered_paired_bootstrap(
    preds_a: Dict[str, Any],
    preds_b: Dict[str, Any],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare model B vs model A via paired bootstrap resampling over source images.

    Preserves within-source-image correlation across crops from the same FOV.
    Reports ``delta = B - A`` in percentage points with 95% percentile CIs and
    two-sided bootstrap p-values.
    """
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if preds_a["sample_ids"] != preds_b["sample_ids"]:
        raise ValueError("Ordered sample_ids mismatch between model A and model B predictions")
    if preds_a["source_images"] != preds_b["source_images"]:
        raise ValueError("Ordered source_images mismatch between model A and model B predictions")
    labels = np.asarray(preds_a["labels"], dtype=np.int64)
    labels_b = np.asarray(preds_b["labels"], dtype=np.int64)
    if not np.array_equal(labels, labels_b):
        raise ValueError("Ground-truth labels mismatch between model A and model B predictions")

    pa = np.asarray(preds_a["predictions"], dtype=np.int64)
    pb = np.asarray(preds_b["predictions"], dtype=np.int64)
    src = preds_a["source_images"]
    present_labels = sorted(set(int(x) for x in labels.tolist()))

    # Group row indices by source_image cleanly.
    cluster_map: Dict[str, List[int]] = {}
    for idx, img in enumerate(src):
        cluster_map.setdefault(str(img), []).append(idx)
    clusters = [np.asarray(idxs, dtype=np.int64) for idxs in cluster_map.values()]
    n_clusters = len(clusters)
    if n_clusters == 0:
        raise ValueError("No source_image clusters available for bootstrap comparison")

    obs_a = _compute_metrics_pct(labels, pa, present_labels)
    obs_b = _compute_metrics_pct(labels, pb, present_labels)

    metric_names = ("accuracy", "macro_f1", "balanced_accuracy")
    deltas: Dict[str, List[float]] = {m: [] for m in metric_names}

    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        boot_idx = np.concatenate([clusters[c] for c in chosen])
        y_boot = labels[boot_idx]
        ma = _compute_metrics_pct(y_boot, pa[boot_idx], present_labels)
        mb = _compute_metrics_pct(y_boot, pb[boot_idx], present_labels)
        for m in metric_names:
            deltas[m].append(mb[m] - ma[m])

    summary: Dict[str, Any] = {
        "n_samples": int(len(labels)),
        "n_clusters": int(n_clusters),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "metrics": {},
    }
    for m in metric_names:
        arr = np.asarray(deltas[m], dtype=np.float64)
        obs_delta = obs_b[m] - obs_a[m]
        ci_low, ci_high = np.percentile(arr, [2.5, 97.5])
        # Continuity-corrected two-sided bootstrap p-value around 0.
        p_le = float((np.sum(arr <= 0.0) + 1) / (n_boot + 1))
        p_ge = float((np.sum(arr >= 0.0) + 1) / (n_boot + 1))
        p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
        summary["metrics"][m] = {
            "model_a": float(obs_a[m]),
            "model_b": float(obs_b[m]),
            "delta_b_minus_a": float(obs_delta),
            "ci95_low": float(ci_low),
            "ci95_high": float(ci_high),
            "p_value_two_sided": p_two,
        }

    return summary
