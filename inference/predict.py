"""Phase 8 — inference pipeline for a single image.

Steps: load calibration -> undistort -> resize -> normalize -> segment ->
threshold -> upsample mask back to the original (undistorted) resolution ->
extract the largest contour -> build an overlay. Measurement (Phase 9) is run
at original resolution so millimeter conversion stays accurate.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch

from calibration.calibrate import CameraCalibrator
from models.unet import build_model
from preprocessing.transforms import resize_image, to_model_tensor
from training.checkpoint import CheckpointManager
from utils.visualize import overlay_mask

LOGGER = logging.getLogger("cupseg.infer")


@dataclass
class InferenceResult:
    """Container for one prediction at the original (undistorted) resolution."""

    file_name: str
    undistorted_bgr: np.ndarray      # original-resolution undistorted image
    prob_map: np.ndarray             # float32 [0,1] at original resolution
    mask: np.ndarray                 # uint8 {0,1} at original resolution
    largest_contour: Optional[np.ndarray]
    confidence: float                # mean probability inside the mask
    overlay: np.ndarray


class SegmentationPredictor:
    """Load a trained model + calibration and segment unseen images."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        torch.set_num_threads(int(cfg.num_threads))

        self.calib = CameraCalibrator(cfg.paths.calib_dir)
        if cfg.calibration.enabled:
            self.calib.load()

        self.model = build_model(cfg)
        state = CheckpointManager(cfg.paths.checkpoint_dir).load_best(map_location=cfg.device)
        if state is None:
            raise FileNotFoundError("No checkpoint found. Train the model first.")
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()

        self.size = int(cfg.preprocessing.image_size)
        self.threshold = float(cfg.inference.threshold)
        self.pp = cfg.preprocessing

    def predict(self, image_path: str) -> InferenceResult:
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        if self.cfg.calibration.enabled and self.calib.is_ready:
            bgr = self.calib.undistort_image(bgr, alpha=float(self.cfg.calibration.undistort_alpha))
        orig_h, orig_w = bgr.shape[:2]

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        small = resize_image(rgb, self.size)
        chw = to_model_tensor(small, self.pp.normalize_01, self.pp.use_imagenet_norm,
                              self.pp.imagenet_mean, self.pp.imagenet_std)
        tensor = torch.from_numpy(chw).float().unsqueeze(0).to(self.device)

        with torch.no_grad():
            prob_small = torch.sigmoid(self.model(tensor))[0, 0].cpu().numpy()

        prob_map = cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask = (prob_map >= self.threshold).astype(np.uint8)

        contour = self._largest_contour(mask)
        clean_mask = np.zeros_like(mask)
        if contour is not None:
            cv2.drawContours(clean_mask, [contour], -1, 1, thickness=cv2.FILLED)
            mask = clean_mask

        confidence = float(prob_map[mask > 0].mean()) if mask.any() else 0.0
        overlay = overlay_mask(bgr, mask, color=(0, 0, 255), alpha=0.45)
        if contour is not None:
            cv2.drawContours(overlay, [contour], -1, (0, 255, 0), 2)

        return InferenceResult(
            file_name=os.path.basename(image_path),
            undistorted_bgr=bgr, prob_map=prob_map, mask=mask,
            largest_contour=contour, confidence=confidence, overlay=overlay,
        )

    @staticmethod
    def _largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)
