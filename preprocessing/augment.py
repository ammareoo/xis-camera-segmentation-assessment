"""Phase 4 — training-only data augmentation (Albumentations).

Realistic transforms only (no vertical flips, no extreme color shifts). The
same geometric transform is applied to image and mask. Validation/test data is
never augmented.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def build_train_augmentation(cfg) -> Optional["object"]:
    """Build an Albumentations pipeline from the ``augment`` config block."""
    if not cfg.get("enabled", True):
        return None
    import albumentations as A

    rot = float(cfg.get("rotate_limit_deg", 20))
    trans = float(cfg.get("translate_pct", 0.0625))
    zoom = float(cfg.get("zoom_limit", 0.15))
    blur_limit = int(cfg.get("blur_limit", 5))
    if blur_limit % 2 == 0:
        blur_limit += 1  # kernel size must be odd

    return A.Compose([
        A.HorizontalFlip(p=float(cfg.get("hflip_p", 0.5))),
        A.Affine(
            rotate=(-rot, rot),
            translate_percent=(-trans, trans),
            scale=(1.0 - zoom, 1.0 + zoom),
            p=0.8,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=float(cfg.get("brightness_limit", 0.2)),
            contrast_limit=float(cfg.get("contrast_limit", 0.2)),
            p=0.5,
        ),
        A.GaussNoise(p=float(cfg.get("gauss_noise_p", 0.2))),
        A.GaussianBlur(blur_limit=(3, blur_limit), p=float(cfg.get("blur_p", 0.2))),
    ])


def apply_augmentation(pipeline, image_rgb_uint8: np.ndarray,
                       mask_uint8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply an Albumentations pipeline to an (image, mask) pair."""
    if pipeline is None:
        return image_rgb_uint8, mask_uint8
    out = pipeline(image=image_rgb_uint8, mask=mask_uint8)
    return out["image"], out["mask"]
