# Training Report

## Summary

Training completed on **CPU only** (Intel Core i5-8265U, 8 GB RAM). The full 50-epoch budget ran in approximately **53 minutes**, meeting the ~1 hour target.

| Metric | Best value | Epoch |
|--------|-----------|-------|
| **Validation IoU** | **0.779** | 42 |
| **Validation Dice** | **0.876** | 42 |
| Validation Precision | 0.800 | 42 |
| Validation Recall | 0.911 | 42 |
| Validation F1 | 0.851 | 42 |
| Final train loss | 0.464 | 50 |
| Final val loss | 0.478 | 50 |

Early stopping triggered after epoch 50 (no `val_iou` improvement for 8 consecutive epochs since epoch 42).

---

## Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | MobileNetV2-UNet (~4.45M params) |
| Encoder weights | ImageNet (torchvision) |
| Loss | 0.5 × Dice + 0.5 × BCE |
| Optimizer | Adam, lr = 1×10⁻⁴ |
| Batch size | 4 |
| Max epochs | 50 |
| Early stopping patience | 8 (monitor: `val_iou`) |
| LR scheduler | ReduceLROnPlateau (factor 0.5, patience 4) |
| Encoder freeze | Epochs 1–5 frozen, 6–50 unfrozen |
| Augmentation | Train only (see `preprocessing.md`) |
| Device | CPU, 4 threads |
| Seed | 42 |

---

## Training progression

IoU improved steadily after encoder unfreeze (epoch 6):

| Phase | Epochs | val IoU range | Notes |
|-------|--------|---------------|-------|
| Frozen encoder warm-up | 1–5 | 0.12 → 0.44 | Decoder learns on fixed features |
| Full fine-tuning | 6–42 | 0.54 → **0.779** | Best checkpoint saved |
| Plateau / early stop | 43–50 | 0.56 → 0.74 | No further improvement |

Wall-clock per epoch: ~50 s (frozen) → ~65 s (unfrozen) on the target laptop.

---

## Artifacts

| File | Description |
|------|-------------|
| `outputs/checkpoints/best.pth` | Best model (epoch 42, val IoU 0.779) |
| `outputs/checkpoints/last.pth` | Last epoch (for resume) |
| `outputs/metrics/training_metrics.csv` | Per-epoch metrics table |
| `outputs/metrics/history.json` | Full training history |
| `outputs/metrics/training_curves.png` | Loss / IoU / Dice plots |

---

## What was not done (time constraint)

The following would likely improve results but were out of scope:

- Training beyond 50 epochs or with a lower fine-tuning learning rate
- Hyperparameter search (loss weights, augmentation strength, batch size)
- Test-time augmentation at inference
- Higher input resolution (384+ would better preserve 12 MP detail)
- Starting from a domain-specific pretrained segmentation model (see `model_card.md`)
- k-fold cross-validation

The project prioritized a **complete end-to-end pipeline** (calibration → segmentation → measurement) over squeezing the last few IoU points.

---

## Next steps

```bash
python run.py eval --split valid test    # quantitative + qualitative evaluation
python run.py measure --image test/      # mm measurements on test set
python run.py validate                   # after filling ground_truth.csv
```
