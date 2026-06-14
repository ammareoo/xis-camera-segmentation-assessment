# Dataset Card

## Overview

Custom-collected dataset of **cup photographs** with **COCO instance-segmentation** annotations, exported from Roboflow. Used for binary semantic segmentation (cup vs background) and real-world measurement validation.

Collecting our own dataset was a **project requirement**. A pretrained segmentation model on an external cup dataset was considered but not used — see `model_card.md`.

---

## Splits

| Split | Images | Foreground annotations | Purpose |
|-------|--------|------------------------|---------|
| **train** | 145 | 254 | Model training (with augmentation) |
| **valid** | 44 | 69 | Validation during training, early stopping |
| **test** | 21 | 37 | Final evaluation (never seen during training) |
| **Total** | **210** | **360** | |

Folder layout:

```
train/  _annotations.coco.json  + *.jpg
valid/  _annotations.coco.json  + *.jpg
test/   _annotations.coco.json  + *.jpg
```

---

## Annotation details

| Property | Value |
|----------|-------|
| Format | COCO instance segmentation |
| Foreground class | `category_id = 1` → `"cup"` |
| Ignored class | `category_id = 0` → empty Roboflow supercategory |
| Segmentation encoding | **343 RLE** masks + **17 polygon** masks |
| Multi-instance | Multiple cups per image → **union** into one binary mask |
| Bounding boxes | Present in JSON but **not used** |

---

## Image properties

| Property | Value |
|----------|-------|
| Source | Phone camera (WhatsApp-exported JPEGs) |
| Resolution | ~12 MP (2976×3968, 3060×4080, and transposes) |
| Orientation | Mixed portrait and landscape |
| Reference object | Pakistani Rs.100 banknote visible in many photos |
| Annotation file | `_annotations.coco.json` per split |

---

## Preprocessing applied to this dataset

Before training, every image goes through:

1. **Lens undistortion** (checkerboard calibration)
2. **COCO RLE/polygon → binary mask** at full resolution
3. **Resize to 256×256** (image: bilinear, mask: nearest-neighbor)
4. **Normalize** to [0,1] + ImageNet mean/std
5. **Cache** to `outputs/cache/<split>/`

Training split additionally receives **on-the-fly augmentation** (flip, rotate ±20°, translate, zoom, brightness, contrast, noise, blur). Valid and test splits are **never augmented**.

Full details: **[preprocessing.md](preprocessing.md)**

---

## Known data characteristics

- **Small dataset (210 images):** limits model capacity and generalization; motivated choice of lightweight MobileNetV2 encoder.
- **High resolution source, low resolution training (256×256):** necessary for CPU training speed; some fine boundary detail is lost.
- **RLE majority:** required a custom RLE decoder (pure Python) — standard polygon-only parsers would silently produce empty masks for ~95% of annotations.

---

## Measurement ground truth

Physical cup dimensions (caliper-measured width/height in mm) should be recorded in:

```
measurement/ground_truth.csv
```

At least **10 test samples** with the Rs.100 note visible are needed for Phase 10 accuracy validation. This file is currently a template awaiting manual measurements.
