"""Phase 9 — convert a segmentation mask into real-world width/height (mm).

``measure_from_mask`` finds the largest contour, fits a minimum-area rectangle
and converts the pixel dimensions to millimeters using a pixels-per-mm scale.
``MeasurementPipeline`` ties segmentation (Phase 8) and scale estimation
together and emits an annotated image plus a structured JSON record.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional

import cv2
import numpy as np

from inference.predict import SegmentationPredictor
from measurement.scale import ReferenceScaleEstimator
from utils.io import ensure_dir, save_json

LOGGER = logging.getLogger("cupseg.measure")


def measure_from_mask(mask: np.ndarray, pixels_per_mm: Optional[float]) -> Dict:
    """Measure the largest object in ``mask``.

    Returns pixel dimensions always, and millimeter dimensions when a valid
    ``pixels_per_mm`` is provided.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"detected": False}
    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    (cx, cy), (w_px, h_px), angle = rect
    width_px, height_px = float(max(w_px, h_px)), float(min(w_px, h_px))
    box = cv2.boxPoints(rect)

    x, y, bw, bh = cv2.boundingRect(cnt)
    result = {
        "detected": True,
        "width_px": round(width_px, 2),
        "height_px": round(height_px, 2),
        "rotation_deg": round(float(angle), 2),
        "axis_aligned_bbox_px": [int(x), int(y), int(bw), int(bh)],
        "rotated_box_px": box.astype(float).round(1).tolist(),
        "area_px": float(cv2.contourArea(cnt)),
    }
    if pixels_per_mm and pixels_per_mm > 0:
        result.update({
            "pixels_per_mm": round(float(pixels_per_mm), 4),
            "width_mm": round(width_px / pixels_per_mm, 2),
            "height_mm": round(height_px / pixels_per_mm, 2),
        })
    return result


class MeasurementPipeline:
    """End-to-end: image -> segmentation -> scale -> mm measurement -> outputs."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.predictor = SegmentationPredictor(cfg)
        self.scaler = ReferenceScaleEstimator(cfg)

    def measure(self, image_path: str, save: bool = True) -> Dict:
        pred = self.predictor.predict(image_path)
        focal_px = self.predictor.calib.focal_length_px(pred.undistorted_bgr.shape[1])
        scale = self.scaler.estimate(
            pred.undistorted_bgr, exclude_mask=pred.mask,
            focal_px=focal_px, image_path=image_path,
        )
        measurement = measure_from_mask(pred.mask, scale.pixels_per_mm)
        record = {
            "file_name": pred.file_name,
            "confidence": round(pred.confidence, 4),
            "scale_mode": scale.mode,
            "pixels_per_mm": scale.pixels_per_mm,
            "scale_note": scale.note,
            "measurement": measurement,
        }
        if save:
            self._save_outputs(image_path, pred, scale, measurement, record)
        return record

    def _save_outputs(self, image_path, pred, scale, measurement, record) -> None:
        out_dir = ensure_dir(self.cfg.paths.measurement_dir)
        annotated = pred.overlay.copy()

        if measurement.get("detected"):
            box = np.asarray(measurement["rotated_box_px"], dtype=np.int32)
            cv2.drawContours(annotated, [box], 0, (255, 0, 0), 3)
            label = (f"{measurement.get('width_mm', '?')} x {measurement.get('height_mm', '?')} mm"
                     if "width_mm" in measurement else
                     f"{measurement['width_px']:.0f} x {measurement['height_px']:.0f} px")
            cv2.putText(annotated, label, (box[:, 0].min(), max(box[:, 1].min() - 12, 24)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3, cv2.LINE_AA)

        if scale.quad is not None:
            cv2.polylines(annotated, [scale.quad.reshape(-1, 2).astype(np.int32)], True,
                          (0, 255, 255), 3)

        stem = os.path.splitext(pred.file_name)[0]
        cv2.imwrite(os.path.join(out_dir, f"{stem}_measured.png"), annotated)
        save_json(record, os.path.join(out_dir, f"{stem}_measurement.json"))
        LOGGER.info("Measurement saved for %s: %s", pred.file_name, record["measurement"])
