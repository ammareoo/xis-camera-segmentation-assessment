"""Phase 9 — estimate pixels-per-mm from a known reference object.

Primary reference: a Pakistani Rs.100 banknote (2005 series, 139 mm x 65 mm).
The note is found as a 4-corner quadrilateral whose aspect ratio matches the
note (auto mode). Alternative scale modes: manual pixels-per-mm, manual corners
(sidecar JSON), or focal-length + known distance.

Caveat: automatic banknote detection from natural photos is best-effort. When
it is unreliable, prefer ``manual_ppm`` or ``manual_corners`` for accuracy.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from utils.io import load_json

LOGGER = logging.getLogger("cupseg.scale")


@dataclass
class ScaleResult:
    pixels_per_mm: Optional[float]
    mode: str
    long_px: Optional[float] = None
    short_px: Optional[float] = None
    quad: Optional[np.ndarray] = None
    note: str = ""


class ReferenceScaleEstimator:
    """Compute pixels-per-mm via the configured scale mode."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        m = cfg.measurement
        self.mode = m.scale_mode
        self.long_mm = float(m.reference.long_side_mm)
        self.short_mm = float(m.reference.short_side_mm)
        self.aspect_target = self.long_mm / self.short_mm
        self.aspect_tol = float(m.reference.aspect_ratio_tol)
        self.min_area_frac = float(m.reference.min_area_frac)
        self.max_area_frac = float(m.reference.max_area_frac)

    # ------------------------------------------------------------------ #
    def estimate(self, bgr: np.ndarray, exclude_mask: Optional[np.ndarray] = None,
                 focal_px: Optional[float] = None,
                 image_path: Optional[str] = None) -> ScaleResult:
        if self.mode == "manual_ppm":
            ppm = self.cfg.measurement.get("manual_ppm")
            return ScaleResult(float(ppm) if ppm else None, "manual_ppm",
                               note="from config.measurement.manual_ppm")
        if self.mode == "manual_corners":
            return self._from_manual_corners(image_path)
        if self.mode == "distance":
            return self._from_distance(focal_px)
        return self._from_banknote(bgr, exclude_mask)

    # ------------------------------------------------------------------ #
    def _from_distance(self, focal_px: Optional[float]) -> ScaleResult:
        if not focal_px:
            return ScaleResult(None, "distance", note="missing focal length (calibration required)")
        z = float(self.cfg.measurement.distance.object_distance_mm)
        return ScaleResult(focal_px / z, "distance",
                           note=f"ppm = focal_px({focal_px:.1f}) / Z({z}mm)")

    def _from_manual_corners(self, image_path: Optional[str]) -> ScaleResult:
        if not image_path:
            return ScaleResult(None, "manual_corners", note="no image path")
        sidecar = os.path.splitext(image_path)[0] + ".corners.json"
        if not os.path.isfile(sidecar):
            return ScaleResult(None, "manual_corners", note=f"missing {sidecar}")
        quad = np.asarray(load_json(sidecar)["corners"], dtype=np.float32)
        return self._scale_from_quad(quad, "manual_corners")

    def _from_banknote(self, bgr: np.ndarray,
                       exclude_mask: Optional[np.ndarray]) -> ScaleResult:
        quad = self._detect_banknote_quad(bgr, exclude_mask)
        if quad is None:
            return ScaleResult(None, "banknote_auto", note="banknote not detected")
        return self._scale_from_quad(quad, "banknote_auto")

    # ------------------------------------------------------------------ #
    def _scale_from_quad(self, quad: np.ndarray, mode: str) -> ScaleResult:
        rect = cv2.minAreaRect(quad.astype(np.float32))
        (w, h) = rect[1]
        long_px, short_px = max(w, h), min(w, h)
        if short_px <= 0:
            return ScaleResult(None, mode, note="degenerate quad")
        ppm = 0.5 * (long_px / self.long_mm + short_px / self.short_mm)
        return ScaleResult(ppm, mode, long_px=long_px, short_px=short_px, quad=quad,
                           note=f"long={long_px:.1f}px short={short_px:.1f}px")

    def _detect_banknote_quad(self, bgr: np.ndarray,
                             exclude_mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
        h, w = bgr.shape[:2]
        img_area = float(h * w)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 7, 50, 50)
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        best, best_score = None, 1e9
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area_frac * img_area or area > self.max_area_frac * img_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            rect = cv2.minAreaRect(approx)
            (rw, rh) = rect[1]
            if min(rw, rh) <= 0:
                continue
            aspect = max(rw, rh) / min(rw, rh)
            if abs(aspect - self.aspect_target) > self.aspect_tol * self.aspect_target:
                continue
            if exclude_mask is not None and self._overlaps(approx, exclude_mask, w, h):
                continue
            score = abs(aspect - self.aspect_target)
            if score < best_score:
                best, best_score = approx.reshape(-1, 2), score
        if best is not None:
            LOGGER.info("Banknote candidate found (aspect score %.3f).", best_score)
        return best

    @staticmethod
    def _overlaps(quad: np.ndarray, exclude_mask: np.ndarray, w: int, h: int) -> bool:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [quad.reshape(-1, 2).astype(np.int32)], 1)
        inter = np.logical_and(m > 0, exclude_mask > 0).sum()
        return inter > 0.3 * (m > 0).sum()
