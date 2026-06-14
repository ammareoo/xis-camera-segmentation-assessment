"""Phase 1 — Intrinsic camera calibration and undistortion (OpenCV).

Implements the three required entry points:

* :meth:`CameraCalibrator.calibrate_camera` — estimate the camera matrix and
  distortion coefficients from checkerboard images.
* :meth:`CameraCalibrator.undistort_image` — remove lens distortion from one
  image (intrinsics are scaled to the target resolution).
* :meth:`CameraCalibrator.undistort_dataset` — undistort an entire folder.

Engineering notes
------------------
* The physical checkerboard square size only affects the *extrinsics*; the
  camera matrix and distortion coefficients are unaffected, so undistortion is
  valid even when the true square size is unknown.
* Distortion coefficients are defined in normalized image coordinates, so the
  calibration generalizes across resolutions if ``fx, fy, cx, cy`` are scaled
  by the width/height ratio. This lets us undistort 12 MP cup photos with
  intrinsics estimated from smaller checkerboard frames.
* If calibration is disabled or no board is found, undistortion degrades
  gracefully to an identity transform (with a warning).
"""
from __future__ import annotations

import glob
import logging
import os
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from utils.io import ensure_dir, save_json, save_npy

LOGGER = logging.getLogger("cupseg.calibration")

# Candidate (cols, rows) inner-corner counts tried during auto-detection.
_CANDIDATE_BOARDS: Tuple[Tuple[int, int], ...] = (
    (9, 6), (6, 9), (8, 6), (6, 8), (7, 6), (6, 7), (9, 7), (7, 9),
    (11, 7), (7, 11), (8, 5), (5, 8), (7, 5), (5, 7), (10, 7), (7, 10),
    (11, 8), (8, 11),
)

_SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


class CameraCalibrator:
    """Estimate, persist and apply monocular intrinsic calibration."""

    def __init__(self, output_dir: str = "calibration/outputs") -> None:
        self.output_dir = output_dir
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
        self.calib_image_size: Optional[Tuple[int, int]] = None  # (w, h)
        self._map_cache: dict = {}

    # ------------------------------------------------------------------ #
    # Calibration
    # ------------------------------------------------------------------ #
    def _auto_detect_board(self, gray_images: Sequence[np.ndarray]) -> Optional[Tuple[int, int]]:
        """Find the inner-corner grid that is detectable across sample images."""
        for board in _CANDIDATE_BOARDS:
            hits = 0
            for gray in gray_images:
                found, _ = cv2.findChessboardCorners(
                    gray, board,
                    flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
                )
                hits += int(found)
            if hits >= max(1, len(gray_images) // 2):
                LOGGER.info("Auto-detected checkerboard inner corners: %s", board)
                return board
        return None

    def calibrate_camera(self, images_glob: str,
                         board_inner_corners: Optional[Sequence[int]] = None,
                         square_size_mm: float = 1.0) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run intrinsic calibration over checkerboard images.

        Returns ``(camera_matrix, dist_coeffs, mean_reprojection_error)`` and
        writes ``camera_matrix.npy``, ``dist_coeffs.npy`` and
        ``reprojection_error.json`` into ``output_dir``.
        """
        paths = sorted(glob.glob(images_glob))
        if not paths:
            raise FileNotFoundError(f"No calibration images match: {images_glob}")
        LOGGER.info("Found %d calibration images.", len(paths))

        grays: List[np.ndarray] = []
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                LOGGER.warning("Unreadable image skipped: %s", path)
                continue
            grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if not grays:
            raise RuntimeError("No readable calibration images.")

        image_size = (grays[0].shape[1], grays[0].shape[0])  # (w, h)

        board = tuple(board_inner_corners) if board_inner_corners else None
        if board is None:
            board = self._auto_detect_board(grays[: min(6, len(grays))])
        if board is None:
            raise RuntimeError(
                "Could not auto-detect a checkerboard. Set calibration.board_inner_corners."
            )

        # 3D object points for one board (Z=0 plane), scaled by square size.
        objp = np.zeros((board[0] * board[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2)
        objp *= float(square_size_mm)

        obj_points: List[np.ndarray] = []
        img_points: List[np.ndarray] = []
        used = 0
        for gray, path in zip(grays, paths):
            found, corners = cv2.findChessboardCorners(
                gray, board,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )
            if not found:
                continue
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), _SUBPIX_CRITERIA)
            obj_points.append(objp)
            img_points.append(corners)
            used += 1

        if used < 5:
            raise RuntimeError(f"Only {used} usable boards found; need >= 5 for stable calibration.")
        LOGGER.info("Using %d/%d images with detected boards %s.", used, len(paths), board)

        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, image_size, None, None
        )

        # Per-image reprojection error.
        per_image_errors: List[float] = []
        for i in range(len(obj_points)):
            proj, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
            err = cv2.norm(img_points[i], proj, cv2.NORM_L2) / len(proj)
            per_image_errors.append(float(err))
        mean_error = float(np.mean(per_image_errors))

        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.calib_image_size = image_size
        self._map_cache.clear()

        ensure_dir(self.output_dir)
        save_npy(camera_matrix, os.path.join(self.output_dir, "camera_matrix.npy"))
        save_npy(dist_coeffs, os.path.join(self.output_dir, "dist_coeffs.npy"))
        save_json(
            {
                "mean_reprojection_error_px": mean_error,
                "rms_reprojection_error_px": float(ret),
                "per_image_error_px": per_image_errors,
                "num_images_used": used,
                "board_inner_corners": list(board),
                "square_size_mm": float(square_size_mm),
                "calibration_image_size": list(image_size),
            },
            os.path.join(self.output_dir, "reprojection_error.json"),
        )

        if mean_error > 1.0:
            LOGGER.warning("Mean reprojection error %.3f px is high (> 1.0).", mean_error)
        LOGGER.info("Calibration done. Mean reprojection error = %.4f px.", mean_error)
        return camera_matrix, dist_coeffs, mean_error

    # ------------------------------------------------------------------ #
    # Loading persisted calibration
    # ------------------------------------------------------------------ #
    def load(self) -> bool:
        """Load persisted intrinsics. Returns ``True`` on success."""
        cm = os.path.join(self.output_dir, "camera_matrix.npy")
        dc = os.path.join(self.output_dir, "dist_coeffs.npy")
        meta = os.path.join(self.output_dir, "reprojection_error.json")
        if not (os.path.isfile(cm) and os.path.isfile(dc)):
            return False
        self.camera_matrix = np.load(cm)
        self.dist_coeffs = np.load(dc)
        if os.path.isfile(meta):
            from utils.io import load_json

            self.calib_image_size = tuple(load_json(meta).get("calibration_image_size", []))  # type: ignore
            if len(self.calib_image_size) != 2:
                self.calib_image_size = None
        self._map_cache.clear()
        return True

    @property
    def is_ready(self) -> bool:
        return self.camera_matrix is not None and self.dist_coeffs is not None

    def focal_length_px(self, target_width: int) -> Optional[float]:
        """Return fx scaled to a target image width (for distance-based scaling)."""
        if not self.is_ready or not self.calib_image_size:
            return None
        sx = target_width / self.calib_image_size[0]
        return float(self.camera_matrix[0, 0] * sx)

    # ------------------------------------------------------------------ #
    # Undistortion
    # ------------------------------------------------------------------ #
    def _scaled_matrix(self, width: int, height: int) -> np.ndarray:
        """Scale the calibrated intrinsics to a (width, height) target."""
        assert self.camera_matrix is not None
        if not self.calib_image_size:
            return self.camera_matrix.copy()
        cw, ch = self.calib_image_size
        sx, sy = width / cw, height / ch
        mtx = self.camera_matrix.copy()
        mtx[0, 0] *= sx  # fx
        mtx[0, 2] *= sx  # cx
        mtx[1, 1] *= sy  # fy
        mtx[1, 2] *= sy  # cy
        return mtx

    def undistort_image(self, image: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        """Undistort one BGR image, preserving its resolution.

        Falls back to an identity (copy) when calibration is unavailable.
        """
        if not self.is_ready:
            LOGGER.debug("Calibration not ready; returning image unchanged.")
            return image
        h, w = image.shape[:2]
        cache_key = (w, h, round(alpha, 3))
        if cache_key not in self._map_cache:
            mtx = self._scaled_matrix(w, h)
            new_mtx, _ = cv2.getOptimalNewCameraMatrix(mtx, self.dist_coeffs, (w, h), alpha, (w, h))
            map1, map2 = cv2.initUndistortRectifyMap(
                mtx, self.dist_coeffs, None, new_mtx, (w, h), cv2.CV_16SC2
            )
            self._map_cache[cache_key] = (map1, map2)
        map1, map2 = self._map_cache[cache_key]
        return cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)

    def undistort_dataset(self, input_dir: str, output_dir: str,
                          exts: Sequence[str] = (".jpg", ".jpeg", ".png"),
                          alpha: float = 1.0) -> int:
        """Undistort every image in ``input_dir`` into ``output_dir``."""
        ensure_dir(output_dir)
        count = 0
        for name in sorted(os.listdir(input_dir)):
            if os.path.splitext(name)[1].lower() not in exts:
                continue
            img = cv2.imread(os.path.join(input_dir, name))
            if img is None:
                continue
            out = self.undistort_image(img, alpha=alpha)
            cv2.imwrite(os.path.join(output_dir, name), out)
            count += 1
        LOGGER.info("Undistorted %d images from %s -> %s", count, input_dir, output_dir)
        return count
