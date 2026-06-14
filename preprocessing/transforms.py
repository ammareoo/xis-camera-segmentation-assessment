"""Phase 3 — deterministic preprocessing transforms.

* Images are resized to ``image_size`` with bilinear interpolation.
* Masks are resized with **nearest-neighbor** interpolation to stay binary.
* Pixels are scaled to ``[0, 1]``; for the ImageNet-pretrained encoder we then
  apply the standard ImageNet mean/std (toggle via config).
"""
from __future__ import annotations

from typing import Sequence, Tuple

import cv2
import numpy as np


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    """Resize an image (H, W, C) to (size, size) with bilinear interpolation."""
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Resize a binary mask to (size, size) with nearest-neighbor interpolation."""
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def to_model_tensor(image_rgb_uint8: np.ndarray,
                    normalize_01: bool = True,
                    use_imagenet_norm: bool = True,
                    mean: Sequence[float] = (0.485, 0.456, 0.406),
                    std: Sequence[float] = (0.229, 0.224, 0.225)) -> np.ndarray:
    """Convert an RGB uint8 image (H, W, 3) to a normalized CHW float32 array."""
    img = image_rgb_uint8.astype(np.float32)
    if normalize_01:
        img /= 255.0
    if use_imagenet_norm:
        img = (img - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.transpose(img, (2, 0, 1)).copy()


def denormalize_for_view(chw: np.ndarray,
                         use_imagenet_norm: bool = True,
                         mean: Sequence[float] = (0.485, 0.456, 0.406),
                         std: Sequence[float] = (0.229, 0.224, 0.225)) -> np.ndarray:
    """Invert :func:`to_model_tensor` back to an RGB uint8 image for display."""
    img = np.transpose(chw, (1, 2, 0)).astype(np.float32)
    if use_imagenet_norm:
        img = img * np.asarray(std, dtype=np.float32) + np.asarray(mean, dtype=np.float32)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img
