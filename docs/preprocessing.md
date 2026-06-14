# Preprocessing Pipeline

This document explains **every preprocessing step** applied to the cup dataset before training, during training, and at inference. Preprocessing is split into an **offline cache** (run once) and **on-the-fly augmentation** (training only).

---

## Why preprocessing matters on this hardware

Each raw image is roughly **12 megapixels** (portrait or landscape phone photos, typically 2976×3968 or 3060×4080). On a **CPU-only** laptop (Intel Core i5-8265U, 8 GB RAM), decoding and undistorting 210 full-resolution JPEGs **every epoch** would dominate training time. The pipeline therefore **preprocesses once**, saves compact arrays to disk, and reloads them on every subsequent epoch.

---

## Step-by-step pipeline

### 1. Camera undistortion (Phase 1 → applied during cache build)

Before any resize or normalization, each image is **lens-corrected** using intrinsics from checkerboard calibration:

```
Raw JPEG  →  cv2.undistort (scaled camera matrix)  →  undistorted BGR image
```

- Calibration used **20 checkerboard images** (11×7 inner corners) with mean reprojection error **0.021 px**.
- Intrinsics are **scaled to each image's resolution**, so 12 MP cup photos can be undistorted even though calibration frames were smaller (1024×576).
- **Note:** calibration images came from a different camera than the cup photos, so undistortion is approximate. For production use, recalibrate with the same phone that captured the cups.

Undistortion is controlled by `config.yaml`:

```yaml
preprocessing:
  undistort_before_cache: true
calibration:
  enabled: true
```

---

### 2. COCO annotation → binary mask (Phase 2)

Annotations are exported in **COCO instance-segmentation** format. For this project they are converted to a **single binary mask per image**:

| Property | Detail |
|----------|--------|
| Foreground class | `category_id == 1` (`cup`) only |
| Multiple cups | Union of **all** cup annotations in that image |
| Format | Mostly **COCO RLE** (343 annotations); a few polygons (17) |
| Degenerate polygons | Skipped if fewer than 3 vertices |

The mask is built at **full original resolution** before any resize.

---

### 3. Resize (Phase 3)

Both image and mask are resized to **256×256**:

| Data | Interpolation | Reason |
|------|---------------|--------|
| **Image** (RGB) | Bilinear | Smooth intensity transitions |
| **Mask** (binary) | **Nearest-neighbor** | Preserves hard 0/1 boundaries — no fractional labels |

This matches the model input size and keeps training within the ~1 hour CPU budget.

---

### 4. Pixel normalization (Phase 3)

Images are converted to float tensors in two steps:

1. **Scale to [0, 1]** — divide uint8 values by 255.
2. **ImageNet normalization** — subtract mean `[0.485, 0.456, 0.406]` and divide by std `[0.229, 0.224, 0.225]`.

ImageNet stats are applied because the encoder (**MobileNetV2**) was pretrained on ImageNet. Masks are **not** normalized — they stay binary `{0, 1}`.

---

### 5. Disk cache (Phase 3 — performance critical)

After undistort + resize, arrays are saved once per split:

```
outputs/cache/
  train/   images.npy  (145, 256, 256, 3) uint8 RGB
           masks.npy   (145, 256, 256)    uint8 {0,1}
  valid/   ...
  test/    ...
```

Subsequent training epochs **load from cache** instead of re-decoding 12 MP JPEGs. Building the full cache for 210 images takes ~1–2 minutes; each training epoch then runs in ~60–80 seconds on the target laptop.

Rebuild the cache after changing calibration or preprocessing settings:

```bash
python run.py preprocess
```

---

### 6. Data augmentation — training split only (Phase 4)

Augmentation is applied **on-the-fly** when `CupSegmentationDataset` is loaded with `augment=True`. **Validation and test splits are never augmented.**

| Transform | Setting | Purpose |
|-----------|---------|---------|
| Horizontal flip | p = 0.5 | Viewpoint variation |
| Rotation | ±20° | Slight orientation change |
| Translation | ±6.25% | Position jitter |
| Zoom (scale) | ±15% | Distance variation |
| Brightness / contrast | ±20% | Lighting variation |
| Gaussian noise | p = 0.2 | Sensor noise robustness |
| Gaussian blur | p = 0.2 | Mild defocus |

Unrealistic transforms (vertical flip, extreme color shifts) are **deliberately excluded** to avoid teaching the model impossible cup orientations.

---

## Preprocessing at inference (Phase 8)

Inference on a **new, unseen image** follows a slightly different path because there is no ground-truth mask:

```
Load image
  → Undistort (same calibration as training)
  → Resize to 256×256 + ImageNet normalize
  → Model forward pass → probability map
  → Threshold at 0.5 → binary mask
  → Upsample mask back to original (undistorted) resolution  ← important for measurement
```

The mask is upsampled to full resolution **before** pixel-to-mm conversion so cup dimensions are measured in the correct pixel space.

---

## Configuration reference

All preprocessing parameters live in `config.yaml`:

```yaml
preprocessing:
  image_size: 256
  normalize_01: true
  use_imagenet_norm: true
  undistort_before_cache: true
  rebuild_cache: false

augment:
  enabled: true
  hflip_p: 0.5
  rotate_limit_deg: 20
  translate_pct: 0.0625
  zoom_limit: 0.15
  brightness_limit: 0.2
  contrast_limit: 0.2
  gauss_noise_p: 0.2
  blur_p: 0.2
```
