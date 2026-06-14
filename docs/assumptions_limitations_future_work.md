# Assumptions, Limitations & Future Work

## Assumptions

### Dataset
- **Single foreground class:** only `category_id == 1` (`cup`) is segmented; all cups in one image are merged into a single binary mask.
- **Custom-collected data:** all 210 images were captured and annotated specifically for this project (145 train / 44 valid / 21 test). Using a pretrained model on someone else's cup dataset was considered but rejected — see Model Card.
- **Annotation format:** mostly COCO RLE masks exported from Roboflow; parsed in pure Python without pycocotools.

### Measurement
- The **Pakistani Rs.100 banknote** (2005 series, **139 × 65 mm**) is used as the scale reference. This size is **fixed and universal** for all notes of that series.
- The note and the cup lie on approximately the **same plane** (same table surface, similar distance from camera).
- The cup is roughly **fronto-parallel** to the camera so a minimum-area rectangle approximates true width/height.

### Calibration
- Checkerboard calibration (20 images, 11×7 corners, 0.021 px reprojection error) provides lens undistortion.
- Calibration images were from a **different camera** than the cup photos; intrinsics are scaled per-resolution but undistortion is approximate.

---

## Limitations

### Dataset size (210 images)
- Small dataset limits generalization to unseen cup shapes, materials, and lighting.
- Multiple cups per image are merged into one mask — individual cup instance segmentation is not supported.
- No class imbalance handling needed (single class), but background diversity is limited to the scenes captured.

### Hardware & time constraints
- **CPU-only training** on an i5-8265U / 8 GB laptop capped model size and training duration.
- Training ran **50 epochs in ~53 minutes** — sufficient for a working pipeline but not for exhaustive hyperparameter tuning.
- **Extended fine-tuning was not possible:** no learning-rate warmup, no cosine schedule, no training beyond 50 epochs, no test-time augmentation, no higher resolution (384+), no cross-validation. These would likely improve IoU by a few points but were cut due to time.
- Best result: **val IoU = 0.779, val Dice = 0.876** at epoch 42. Further improvement would require more compute time.

### Transfer learning choice
- We used **ImageNet-pretrained MobileNetV2**, not a segmentation model pretrained on cups or household objects.
- A domain-specific checkpoint could provide better starting features, but:
  - The project **required collecting our own dataset**, and relying heavily on a third-party pretrained cup model might not demonstrate independent work.
  - No suitable openly licensed cup-segmentation checkpoint was identified within the time budget.
- This is an honest trade-off: ImageNet transfer learning + custom U-Net decoder + custom annotations.

### Measurement accuracy
- **Automatic banknote detection** is best-effort (edge-based quadrilateral search). It can fail on cluttered backgrounds, folded notes, or partial occlusion.
- **Monocular measurement** has no true depth — if the cup is tilted or at a different distance than the note, mm values will be wrong.
- **Phase 10 validation** (MAE/MPE vs caliper ground truth) has not been run yet — awaiting manual measurements in `ground_truth.csv`.

### Calibration mismatch
- Cup photos were taken with a **phone camera**; checkerboard calibration used a **different camera**. Undistortion helps but is not exact. Recalibrating with the same phone would improve results.

---

## Future work

| Priority | Improvement | Expected benefit |
|----------|-------------|----------------|
| High | Fill `ground_truth.csv` and run Phase 10 validation | Quantify mm accuracy |
| High | Recalibrate with the **same phone** used for cup photos | Better undistortion |
| High | **ArUco marker** or printed fiducial instead of banknote auto-detect | Robust, automatic scale |
| Medium | Train longer / lower LR fine-tuning phase | +2–5 IoU points |
| Medium | Input resolution 384×384 or 512×512 | Better boundary detail on 12 MP images |
| Medium | Test-time augmentation (TTA) | More stable predictions |
| Medium | Per-instance masks instead of merged union | Multi-cup scenes |
| Low | Domain-pretrained encoder (if ethically acceptable) | Better features for cups |
| Low | GPU training for larger models (DeepLabV3+, SegFormer) | Higher accuracy, slower iteration |
| Low | Perspective rectification of cup plane before measuring | Reduce tilt error |

---

## Honest project scope statement

This project delivers a **complete, reproducible, CPU-feasible pipeline** from raw photos to millimeter measurements. It prioritizes **end-to-end engineering** (calibration → preprocessing → training → inference → measurement → documentation) over maximizing a single metric. The IoU of ~0.78 on 145 training images with a lightweight model on CPU is a practical result given the constraints — not state-of-the-art, but functional and explainable.
