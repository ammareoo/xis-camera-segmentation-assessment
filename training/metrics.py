"""Segmentation metrics: IoU, Dice, precision, recall, F1 + pixel confusion.

Metrics are accumulated over batches at the pixel level so the epoch value is
computed from the global confusion totals (not an average of per-batch ratios).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

_EPS = 1e-7


def binary_stats(logits: torch.Tensor, targets: torch.Tensor,
                 threshold: float = 0.5) -> Tuple[int, int, int, int]:
    """Return pixel ``(tp, fp, fn, tn)`` for a logits/targets batch."""
    preds = (torch.sigmoid(logits) >= threshold).float()
    t = (targets >= 0.5).float()
    tp = float((preds * t).sum())
    fp = float((preds * (1 - t)).sum())
    fn = float(((1 - preds) * t).sum())
    tn = float(((1 - preds) * (1 - t)).sum())
    return int(tp), int(fp), int(fn), int(tn)


class SegMetrics:
    """Accumulate confusion totals and derive segmentation metrics."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        tp, fp, fn, tn = binary_stats(logits, targets, self.threshold)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn

    def compute(self) -> Dict[str, float]:
        tp, fp, fn = self.tp, self.fp, self.fn
        iou = tp / (tp + fp + fn + _EPS)
        dice = 2 * tp / (2 * tp + fp + fn + _EPS)
        precision = tp / (tp + fp + _EPS)
        recall = tp / (tp + fn + _EPS)
        f1 = 2 * precision * recall / (precision + recall + _EPS)
        return {
            "iou": iou, "dice": dice, "precision": precision,
            "recall": recall, "f1": f1,
        }

    def confusion_matrix(self) -> np.ndarray:
        """2x2 pixel confusion matrix: rows=true (bg, cup), cols=pred (bg, cup)."""
        return np.array([[self.tn, self.fp], [self.fn, self.tp]], dtype=np.int64)
