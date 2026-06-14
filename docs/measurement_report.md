# Measurement Report

## Reference object: Pakistani Rs.100 banknote

Real-world measurement requires converting **pixels to millimeters**. Camera intrinsics alone cannot do this — you need an object of **known physical size** visible in the same image as the cup.

### Why the Rs.100 note?

The **State Bank of Pakistan Rs.100 banknote** (2005 reduced-size series, still in circulation) was chosen because:

1. **Fixed, universal dimensions** — every genuine note of this series is the same size, regardless of wear (within printing tolerance):
   - **Long side: 139 mm**
   - **Short side: 65 mm**
   - Aspect ratio: 139 / 65 ≈ **2.138**

2. **Readily available** — the note appears in many of the project photos alongside the cup, placed on the same surface.

3. **No custom calibration target needed** — unlike printing an ArUco marker or checkerboard square, a banknote is something anyone already has.

These dimensions are configured in `config.yaml`:

```yaml
measurement:
  scale_mode: banknote_auto
  reference:
    name: "PKR 100 banknote"
    long_side_mm: 139.0
    short_side_mm: 65.0
```

> **Note:** Older pre-2005 Rs.100 notes were larger (165 × 73 mm). This project assumes the **current 139 × 65 mm** series. If an old note is used, update the config values.

---

## Measurement pipeline

```
Undistorted image (full resolution)
  │
  ├─ Segmentation model → binary cup mask
  │     └─ Largest connected component
  │           └─ cv2.minAreaRect → width_px, height_px
  │
  └─ Banknote detector → quadrilateral matching aspect ratio 139:65
        └─ minAreaRect on note → long_px, short_px
              └─ pixels_per_mm = average(long_px/139, short_px/65)
                    │
                    └─ width_mm  = width_px  / pixels_per_mm
                       height_mm = height_px / pixels_per_mm
```

### Banknote detection (`scale_mode: banknote_auto`)

The detector searches for a **4-corner quadrilateral** in the image whose aspect ratio matches 139:65 within a tolerance. It excludes regions that overlap the cup mask. This is best-effort — cluttered backgrounds or partially occluded notes may cause detection failure.

**Fallback modes** if auto-detection fails:

| Mode | When to use |
|------|-------------|
| `manual_ppm` | You know pixels-per-mm from a previous measurement |
| `manual_corners` | Provide `<image>.corners.json` with 4 note corner coordinates |
| `distance` | Known camera-to-object distance + focal length from calibration |

---

## Outputs

For each measured image, the pipeline writes:

| File | Content |
|------|---------|
| `outputs/measurement/<name>_measured.png` | Annotated image with cup box + mm labels + note outline |
| `outputs/measurement/<name>_measurement.json` | Structured result (px, mm, confidence, scale info) |

Example JSON fields:

```json
{
  "file_name": "IMG_....jpg",
  "confidence": 0.87,
  "scale_mode": "banknote_auto",
  "pixels_per_mm": 3.42,
  "measurement": {
    "width_px": 280.5,
    "height_px": 310.2,
    "width_mm": 82.0,
    "height_mm": 90.7,
    "rotation_deg": -12.3
  }
}
```

---

## Accuracy validation (Phase 10)

To validate measurement accuracy:

1. Fill `measurement/ground_truth.csv` with **≥10 samples**:
   ```csv
   file_name,gt_width_mm,gt_height_mm
   IMG_20260614_112334_jpg.rf.bea11fc....jpg,82.0,95.0
   ```
2. Each sample must include the Rs.100 note in the photo.
3. Ground-truth values should come from a **physical caliper** measurement of the cup.
4. Run: `python run.py validate`

The validator reports **MAE, MPE (%), RMSE, and Max Error** for width and height, plus histogram and scatter plots in `outputs/measurement/`.

**Status:** Validation has not been run yet — `ground_truth.csv` is still a template awaiting caliper measurements.

---

## Known error sources

| Source | Effect |
|--------|--------|
| Cup not parallel to image plane | minAreaRect over-estimates dimensions |
| Note not coplanar with cup | Scale differs between note and cup → systematic error |
| Banknote auto-detection failure | No mm output (falls back or skips) |
| Segmentation boundary error | ±1–3 px on edges → proportional mm error |
| Note wear / not flat | Measured note size deviates from 139×65 mm |
| Perspective (phone held at angle) | Rectangular objects appear trapezoidal |
