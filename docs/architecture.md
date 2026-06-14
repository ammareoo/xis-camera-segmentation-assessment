# Architecture

## System overview

An end-to-end computer vision pipeline for **cup segmentation** and **real-world measurement in millimeters**, designed to run entirely on **CPU** within practical time limits.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        OFFLINE (once)                               │
│  Checkerboard photos → calibrate_camera() → camera_matrix.npy       │
│  COCO dataset → undistort → resize 256 → cache to disk              │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        TRAINING (CPU, ~1 hour)                      │
│  Cached tensors → augment (train) → MobileNetV2-UNet → Dice+BCE    │
│  → val IoU monitoring → best.pth checkpoint                         │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     INFERENCE + MEASUREMENT                         │
│  New image → undistort → segment → upsample mask                    │
│  → largest contour → minAreaRect (cup px dimensions)                │
│  → detect Rs.100 note → pixels_per_mm → width_mm, height_mm       │
│  → annotated image + JSON                                           │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Module map

| Module | Phase | Responsibility |
|--------|-------|----------------|
| `calibration/` | 1 | Intrinsic calibration, undistortion |
| `dataset/` | 2 | COCO RLE/polygon → binary masks, PyTorch Dataset |
| `preprocessing/` | 3–4 | Resize, normalize, disk cache, augmentation |
| `models/` | 5 | MobileNetV2-UNet (ImageNet encoder, U-Net decoder) |
| `training/` | 6 | Loss, metrics, trainer, checkpointing |
| `evaluation/` | 7 | IoU/Dice/P/R/F1, confusion matrix, overlays |
| `inference/` | 8 | Single-image segmentation pipeline |
| `measurement/` | 9–10 | Banknote scale, mm conversion, validation |
| `utils/` | — | Config, logging, seeding, visualization, reports |
| `run.py` | — | CLI orchestrating all phases |

---

## Preprocessing (detailed)

See **[preprocessing.md](preprocessing.md)** for the full step-by-step explanation. Summary:

1. **Undistort** each 12 MP image using calibrated intrinsics
2. **Parse COCO** annotations (mostly RLE) → binary cup mask at full resolution
3. **Resize** image (bilinear) and mask (nearest) to 256×256
4. **Normalize** image to [0,1] then ImageNet mean/std
5. **Cache** to `outputs/cache/` — avoids re-decoding JPEGs every epoch
6. **Augment** on-the-fly for training only (flip, rotate, zoom, brightness, noise, blur)

At inference, the predicted mask is **upsampled back to original resolution** before measurement so pixel dimensions are accurate.

---

## Model choice rationale

See **[model_card.md](model_card.md)** for full details. In short:

- **210 images** → need a small model + transfer learning to avoid overfitting
- **i5-8265U / 8 GB / CPU only** → MobileNetV2 is fast enough for ~1 hour training
- **Time limit** → U-Net + MobileNetV2 is a proven, low-risk architecture
- **ImageNet pretraining** used instead of a domain-specific checkpoint (custom dataset was mandatory; using a third-party cup model could undermine the dataset requirement)

---

## Measurement reference

See **[measurement_report.md](measurement_report.md)**. The **Pakistani Rs.100 banknote** (139 × 65 mm, fixed universal size) provides the pixel-to-mm scale. Automatic quadrilateral detection finds the note in the image; cup dimensions come from `cv2.minAreaRect` on the largest segmentation contour.

---

## Hardware target

| Component | Value |
|-----------|-------|
| CPU | Intel Core i5-8265U (8th gen, 4 cores @ 1.80 GHz) |
| RAM | 8 GB |
| GPU | Intel UHD 620 — not used |
| Training time | ~53 minutes (50 epochs) |
| Epoch time | ~60–80 seconds (after encoder unfreeze) |

---

## Data flow diagram

```
Input image (12 MP JPEG)
    │
    ├─[calibration]─→ undistorted image
    │
    ├─[preprocess]──→ 256×256 normalized tensor ──→ U-Net ──→ prob mask
    │                                                      │
    │                                                      ▼
    │                                              threshold → binary mask
    │                                                      │
    │                                              upsample to original W×H
    │                                                      │
    │                                              largest contour
    │                                                      │
    │                                              minAreaRect → width_px, height_px
    │
    └─[measurement]─→ detect Rs.100 note (139×65 mm)
                           │
                           ▼
                      pixels_per_mm
                           │
                           ▼
                      width_mm, height_mm
                           │
                           ▼
                      annotated PNG + JSON
```
