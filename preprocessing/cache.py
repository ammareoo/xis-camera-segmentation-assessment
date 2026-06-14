"""On-disk preprocessing cache.

Decoding 12 MP JPEGs (and undistorting them) every epoch is the dominant CPU
cost on the target laptop. We therefore preprocess each split **once** —
undistort -> resize to 256 -> store as compact ``uint8`` arrays — and reload
from disk on subsequent epochs.

Layout::

    <cache_dir>/<split>/images.npy   # (N, S, S, 3) uint8 RGB
    <cache_dir>/<split>/masks.npy    # (N, S, S)    uint8 {0,1}
    <cache_dir>/<split>/index.json   # file names + meta
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from calibration.calibrate import CameraCalibrator
from dataset.coco_parser import CocoSegmentationParser
from preprocessing.transforms import resize_image, resize_mask
from utils.io import ensure_dir, load_json, save_json

LOGGER = logging.getLogger("cupseg.cache")


class PreprocessCache:
    """Build and load the preprocessed array cache for one split."""

    def __init__(self, cache_dir: str, split: str, image_size: int) -> None:
        self.dir = os.path.join(cache_dir, split)
        self.split = split
        self.image_size = image_size
        self.images_path = os.path.join(self.dir, "images.npy")
        self.masks_path = os.path.join(self.dir, "masks.npy")
        self.index_path = os.path.join(self.dir, "index.json")

    def exists(self) -> bool:
        return all(os.path.isfile(p) for p in (self.images_path, self.masks_path, self.index_path))

    def build(self, parser: CocoSegmentationParser,
              calibrator: Optional[CameraCalibrator] = None,
              undistort: bool = True, alpha: float = 1.0) -> None:
        """Preprocess all records in ``parser`` and write the cache to disk."""
        ensure_dir(self.dir)
        n = len(parser)
        images = np.zeros((n, self.image_size, self.image_size, 3), dtype=np.uint8)
        masks = np.zeros((n, self.image_size, self.image_size), dtype=np.uint8)
        file_names: List[str] = []

        use_undistort = bool(undistort and calibrator is not None and calibrator.is_ready)
        for i in tqdm(range(n), desc=f"caching {self.split}"):
            image_path, mask = parser.get_mask(i)
            bgr = cv2.imread(image_path)
            if bgr is None:
                raise RuntimeError(f"Failed to read image: {image_path}")
            if use_undistort:
                bgr = calibrator.undistort_image(bgr, alpha=alpha)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            images[i] = resize_image(rgb, self.image_size)
            masks[i] = resize_mask(mask, self.image_size)
            file_names.append(os.path.basename(image_path))

        np.save(self.images_path, images)
        np.save(self.masks_path, masks)
        save_json(
            {
                "split": self.split,
                "count": n,
                "image_size": self.image_size,
                "undistorted": use_undistort,
                "file_names": file_names,
            },
            self.index_path,
        )
        LOGGER.info("Cached %d samples for split '%s' (undistorted=%s).", n, self.split, use_undistort)

    def load(self):
        """Return ``(images_uint8, masks_uint8, index_dict)`` from disk."""
        images = np.load(self.images_path, mmap_mode="r")
        masks = np.load(self.masks_path, mmap_mode="r")
        index = load_json(self.index_path)
        return images, masks, index
