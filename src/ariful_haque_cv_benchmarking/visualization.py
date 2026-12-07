"""Matplotlib figures written to the benchmark output folder (headless-safe)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Colour-blind-validated categorical slots + text inks
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.title.set_color(INK)


def plot_class_distribution(dists: Dict[str, Dict[str, int]], class_names: Sequence[str], path: Path) -> None:
    """Grouped bars: full dataset / training / testing counts per class."""
    keys = [("full", "Full dataset"), ("train", "Training (80%)"), ("test", "Testing (20%)")]
    x = np.arange(len(class_names))
    width = 0.27
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(class_names) + 3), 4.6), facecolor=SURFACE)
    for i, (k, label) in enumerate(keys):
        vals = [dists[k][c] for c in class_names]
        ax.bar(x + (i - 1) * width, vals, width * 0.92, label=label, color=SERIES[i], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30 if len(class_names) > 5 else 0, ha="right" if len(class_names) > 5 else "center")
    ax.set_ylabel("Images", color=INK_2)
    ax.set_title("Class distribution (stratified split, seed 42)", fontsize=12, loc="left")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.18 if len(class_names) > 5 else -0.1))
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_model_comparison(summary: pd.DataFrame, path: Path) -> None:
    """2 x 2 panel: accuracy, Macro F1, training time, inference time."""
    ok = summary[summary["Status"] == "success"].copy()
    failed = summary[summary["Status"] != "success"]["Model"].tolist()
    panels = [
        ("Accuracy", "Accuracy", "{:.3f}", (0, 1)),
        ("Macro F1", "Macro F1-score (ranking metric)", "{:.3f}", (0, 1)),
        ("Train Time (s)", "Training time (s)", "{:.2f}", None),
        ("Inference (ms/img)", "Inference time (ms / image)", "{:.3f}", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), facecolor=SURFACE)
    order = ok["Model"].tolist()[::-1]  # best model on top
    for ax, (col, title, fmt, lim) in zip(axes.ravel(), panels):
        vals = ok.set_index("Model").loc[order, col].to_numpy(dtype=float) if order else np.array([])
        y = np.arange(len(order))
        ax.barh(y, vals, height=0.6, color=SERIES[0], zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(order, color=INK)
        ax.set_title(title, fontsize=11, loc="left")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        if lim:
            ax.set_xlim(*lim)
        else:
            ax.set_xlim(0, (vals.max() if len(vals) else 1) * 1.18 or 1)
        for yi, v in zip(y, vals):
            ax.text(v, yi, " " + fmt.format(v), va="center", ha="left", fontsize=8.5, color=INK_2)
        _style(ax)
    note = "Models ranked by Macro F1 (best at top)."
    if failed:
        note += "  Failed: " + ", ".join(failed)
    fig.suptitle("Model comparison", x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.005, note, fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], title: str, path: Path) -> None:
    n = len(class_names)
    size = max(5, 0.6 * n + 3)
    fig, ax = plt.subplots(figsize=(size + 1, size), facecolor=SURFACE)
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9, color=INK)
    ax.set_yticklabels(class_names, fontsize=9, color=INK)
    ax.set_xlabel("Predicted label", color=INK_2)
    ax.set_ylabel("True label", color=INK_2)
    ax.set_title(title, fontsize=12, loc="left", color=INK)
    thresh = cm.max() / 2 if cm.size and cm.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8 if n > 8 else 10,
                    color="white" if cm[i, j] > thresh else INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_prediction_examples(
    images: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str],
    model_name: str, path: Path, per_group: int = 8,
) -> None:
    """Two rows of examples: correct predictions (top) and errors (bottom)."""
    correct = np.flatnonzero(y_true == y_pred)[:per_group]
    wrong = np.flatnonzero(y_true != y_pred)[:per_group]
    fig, axes = plt.subplots(2, per_group, figsize=(1.7 * per_group, 4.6), facecolor=SURFACE)
    for row, (idxs, label) in enumerate([(correct, "Correct"), (wrong, "Incorrect")]):
        for k in range(per_group):
            ax = axes[row, k]
            ax.axis("off")
            if k >= len(idxs):
                continue
            i = idxs[k]
            img = images[i]
            if img.shape[-1] == 1:
                ax.imshow(img[:, :, 0], cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(np.clip(img, 0, 1))
            ax.set_title(f"T: {class_names[y_true[i]]}\nP: {class_names[y_pred[i]]}", fontsize=7.5,
                         color=INK if row == 0 else "#d03b3b")
        axes[row, 0].text(-0.15, 0.5, label, transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="right", fontsize=10, color=INK)
    fig.suptitle(f"Test-set predictions of the best model ({model_name}); T = true, P = predicted",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0.02, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
