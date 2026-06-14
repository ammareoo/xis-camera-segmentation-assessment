"""Visualization helpers: mask overlays, qualitative grids, training curves."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray,
                 color: Tuple[int, int, int] = (0, 0, 255),
                 alpha: float = 0.45) -> np.ndarray:
    """Blend a binary ``mask`` over ``image_bgr`` using ``color``."""
    image_bgr = image_bgr.copy()
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    mask_bool = mask.astype(bool)
    colored = np.zeros_like(image_bgr)
    colored[mask_bool] = color
    blended = cv2.addWeighted(image_bgr, 1.0, colored, alpha, 0.0)
    image_bgr[mask_bool] = blended[mask_bool]
    return image_bgr


def make_triptych(image_bgr: np.ndarray, gt_mask: Optional[np.ndarray],
                  pred_mask: np.ndarray) -> np.ndarray:
    """Stack [image | image+GT | image+prediction] horizontally for review."""
    panels = [image_bgr]
    if gt_mask is not None:
        panels.append(overlay_mask(image_bgr, gt_mask, color=(0, 255, 0)))
    panels.append(overlay_mask(image_bgr, pred_mask, color=(0, 0, 255)))
    height = min(p.shape[0] for p in panels)
    resized = [cv2.resize(p, (int(p.shape[1] * height / p.shape[0]), height)) for p in panels]
    return cv2.hconcat(resized)


def plot_curves(history: dict, out_path: str,
                keys: Sequence[Tuple[str, str]]) -> None:
    """Plot one figure per (train_key, val_key) pair from a training history."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.5))
    if n == 1:
        axes = [axes]
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    for ax, (title, metric) in zip(axes, keys):
        for split in ("train", "val"):
            series = history.get(f"{split}_{metric}")
            if series:
                ax.plot(range(1, len(series) + 1), series, label=f"{split}_{metric}", marker=".")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, out_path: str,
                          labels: Sequence[str] = ("background", "cup")) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Pixel Confusion Matrix")
    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            frac = cm[i, j] / total if total else 0
            ax.text(j, i, f"{cm[i, j]:,}\n({frac:.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_grid(images: List[np.ndarray], out_path: str, cols: int = 2) -> None:
    """Save a vertical/grid montage of equally sized BGR images."""
    if not images:
        return
    rows = (len(images) + cols - 1) // cols
    h = min(im.shape[0] for im in images)
    tiles = [cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)) for im in images]
    w = max(t.shape[1] for t in tiles)
    canvas_rows = []
    for r in range(rows):
        row_tiles = tiles[r * cols:(r + 1) * cols]
        padded = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
                  for t in row_tiles]
        while len(padded) < cols:
            padded.append(np.zeros((h, w, 3), dtype=np.uint8))
        canvas_rows.append(cv2.hconcat(padded))
    cv2.imwrite(out_path, cv2.vconcat(canvas_rows))
