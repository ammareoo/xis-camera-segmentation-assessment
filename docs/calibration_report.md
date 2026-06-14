# Calibration Report

## Method

Monocular intrinsic camera calibration using OpenCV's `calibrateCamera()` with a checkerboard pattern.

| Parameter | Value |
|-----------|-------|
| Calibration images | 20 (left-camera set) |
| Board inner corners | 11 × 7 |
| Square size | 25.0 mm (affects extrinsics only) |
| Calibration frame size | 1024 × 576 px |
| Images used | 20 / 20 (100%) |

## Results

| Metric | Value |
|--------|-------|
| **Mean reprojection error** | **0.021 px** |
| RMS reprojection error | 0.186 px |

Excellent sub-pixel reprojection error indicates reliable corner detection and stable intrinsics.

## Outputs

| File | Description |
|------|-------------|
| `calibration/outputs/camera_matrix.npy` | 3×3 intrinsic matrix |
| `calibration/outputs/dist_coeffs.npy` | Lens distortion coefficients |
| `calibration/outputs/reprojection_error.json` | Per-image errors + metadata |

## How calibration is used

1. **During preprocessing:** every training/valid/test image is undistorted before resize and caching.
2. **During inference:** unseen images are undistorted before segmentation.
3. **For measurement (optional):** focal length in pixels can support distance-based scale (`scale_mode: distance`), but the primary scale reference is the **Rs.100 banknote**, not intrinsics.

Intrinsics are **scaled to each target image's resolution** at undistort time, so 12 MP cup photos can be corrected using calibration from smaller checkerboard frames.

## Important caveat

The checkerboard images were captured with a **different camera** than the cup photos (phone). Undistortion is therefore **approximate** for the cup images. For best results:

- Recapture 20–30 checkerboard photos with the **same phone** used for the cups.
- Re-run `python run.py calibrate` and `python run.py preprocess`.

This limitation is documented in `assumptions_limitations_future_work.md`.

## Command

```bash
python run.py calibrate
```

Board size is configured in `config.yaml`:

```yaml
calibration:
  board_inner_corners: [11, 7]
  images_glob: "C:/Users/Dell/Downloads/checkerboard_Calliberation/data/imgs/leftcamera/*.png"
```
