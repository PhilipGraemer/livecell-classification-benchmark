"""Plotting utilities for training diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

try:
    import seaborn as sns
except ImportError:  # pragma: no cover
    sns = None


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_accs: List[float],
    save_path: str | Path,
) -> None:
    """Save a two-panel figure: loss curves and validation accuracy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, "b-", label="Train")
    ax1.plot(epochs, val_losses, "r-", label="Val")
    ax1.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_accs, "g-", label="Val Accuracy")
    ax2.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    save_path: str | Path,
) -> None:
    """Save a row-normalised confusion matrix heatmap."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)
    cm_pct = cm.astype(float) / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(10, 8))
    if sns is not None:
        sns.heatmap(
            cm_pct,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            vmin=0,
            vmax=100,
        )
    else:
        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticks(range(len(class_names)))
        ax.set_yticklabels(class_names)
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                val = cm_pct[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    color="white" if val > 50 else "black",
                    fontsize=8,
                )

    ax.set(xlabel="Predicted", ylabel="True", title="Confusion Matrix (%)")
    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
