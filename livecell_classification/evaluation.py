"""Evaluation metrics: accuracy, macro F1, ECE, confusion matrix, and Parquet export."""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix as sk_confusion_matrix,
    f1_score,
    recall_score,
)

from livecell_classification.config import CELL_TYPES, NUM_CLASSES


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error.

    Returns ECE as a fraction in [0, 1].
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        prop = mask.mean()
        if prop > 0:
            ece += abs(accuracies[mask].mean() - confidences[mask].mean()) * prop
    return float(ece)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
    teacher_preds: Optional[np.ndarray] = None,
    return_predictions: bool = False,
) -> Dict[str, object]:
    """Comprehensive evaluation on a data split.

    Returns accuracy, macro_f1, balanced_accuracy, ECE, per-class recall,
    confusion_matrix, optional teacher agreement, and optional raw predictions.
    """
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    amp_enabled = bool(use_amp and device.type == "cuda")

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        ctx = (
            torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype)
            if amp_enabled
            else nullcontext()
        )
        with ctx:
            logits = model(images)
        probs = F.softmax(logits, dim=1)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())
        all_probs.append(probs.float().cpu().numpy())

    preds = np.concatenate(all_preds)
    labels_np = np.concatenate(all_labels)
    probs_np = np.concatenate(all_probs)

    acc = float((preds == labels_np).mean() * 100)
    macro_f1 = float(f1_score(labels_np, preds, average="macro") * 100)
    bal_acc = float(balanced_accuracy_score(labels_np, preds) * 100)
    per_class = recall_score(
        labels_np,
        preds,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    ) * 100
    cm = sk_confusion_matrix(labels_np, preds, labels=list(range(NUM_CLASSES))).tolist()
    ece = compute_ece(probs_np, labels_np) * 100
    agreement = (
        float((preds == teacher_preds).mean() * 100)
        if teacher_preds is not None
        else None
    )

    out: Dict[str, object] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "per_class_recall": per_class,
        "confusion_matrix": cm,
        "ece": float(ece),
        "agreement_with_teacher": agreement,
    }
    if return_predictions:
        out["predictions"] = preds
        out["labels"] = labels_np
        out["probabilities"] = probs_np
    return out


def export_predictions_parquet(
    out_path: str | Path,
    *,
    sample_ids: Sequence[str],
    source_images: Sequence[str],
    labels: np.ndarray | Sequence[int],
    predictions: np.ndarray | Sequence[int],
    probabilities: np.ndarray,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write per-sample predictions with stable sample and source-image identities."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    preds_arr = np.asarray(predictions, dtype=np.int64)
    probs_arr = np.asarray(probabilities, dtype=np.float32)

    n = len(sample_ids)
    if not (len(source_images) == n == len(labels_arr) == len(preds_arr) == len(probs_arr)):
        raise ValueError("All prediction columns must have identical sample count")
    if probs_arr.ndim != 2 or probs_arr.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected probabilities shape (N, {NUM_CLASSES}), got {probs_arr.shape}")

    cols: Dict[str, pa.Array] = {
        "sample_id": pa.array(list(sample_ids), type=pa.string()),
        "source_image": pa.array(list(source_images), type=pa.string()),
        "label": pa.array(labels_arr, type=pa.int64()),
        "prediction": pa.array(preds_arr, type=pa.int64()),
    }
    for c_idx in range(NUM_CLASSES):
        cols[f"prob_{c_idx}"] = pa.array(probs_arr[:, c_idx], type=pa.float32())

    meta_payload = {
        "class_names": list(CELL_TYPES),
        **(dict(metadata) if metadata else {}),
    }
    table = pa.table(cols).replace_schema_metadata(
        {b"livecell_predictions_meta": json.dumps(meta_payload, sort_keys=True, default=str).encode("utf-8")}
    )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.partial")
    try:
        pq.write_table(table, str(tmp), compression="zstd")
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest
