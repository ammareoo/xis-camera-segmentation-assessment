# Model Card — MobileNetV2 U-Net

## Model identity

| Field | Value |
|-------|-------|
| **Architecture** | U-Net decoder with skip connections |
| **Encoder** | `torchvision.models.mobilenet_v2` (ImageNet-pretrained) |
| **Task** | Binary semantic segmentation (cup vs background) |
| **Output** | Single-channel logits → sigmoid at inference |
| **Parameters** | ~4.45 million |
| **Input** | 256×256×3 RGB (ImageNet-normalized) |
| **Implementation** | `models/unet.py` → `MobileNetV2UNet` |

---

## Why this model was chosen

This project operated under **three hard constraints** that shaped every architectural decision:

### 1. Very small dataset (210 images)

| Split | Images | Annotations |
|-------|--------|-------------|
| Train | 145 | 254 |
| Valid | 44 | 69 |
| Test | 21 | 37 |

With only 145 training images, a large model would overfit quickly. **MobileNetV2** (~3.5M encoder params) is lightweight enough to generalize on small data while still providing useful feature representations through **ImageNet transfer learning**.

A heavier encoder (ResNet-50, EfficientNet-B4) would likely achieve marginally higher IoU but at the cost of longer training, more RAM, and higher overfitting risk on 145 images.

### 2. Weak hardware (CPU-only)

| Component | Specification |
|-----------|---------------|
| CPU | Intel Core i5-8265U (8th gen, 4 cores) |
| RAM | 8 GB |
| GPU | Intel UHD 620 — **not used for training** |

Training had to complete in **approximately one hour on CPU**. MobileNetV2 is one of the fastest ImageNet backbones available in torchvision, making it the practical choice for this machine. Actual training ran **50 epochs in ~53 minutes** (~60–80 s/epoch after encoder unfreeze).

### 3. Limited time

The full pipeline — calibration, preprocessing, training, evaluation, inference, and measurement — had to be completed within a single development cycle. A simpler, proven architecture (U-Net + MobileNetV2) reduced engineering risk compared to experimenting with multiple backbones or segmentation frameworks.

---

## Transfer learning strategy

### What we used

- **Encoder:** MobileNetV2 weights pretrained on **ImageNet** (1.2M natural images, 1000 classes).
- **Decoder:** Randomly initialized U-Net up-blocks; trained from scratch on cup masks.
- **Schedule:** Encoder **frozen for epochs 1–5** (warm-up on decoder only), then **unfrozen for epochs 6–50** (full fine-tuning).

### What we considered but did not use

We considered starting from a segmentation model **pretrained on a similar domain** (e.g., a cup/mug/household-object segmentation checkpoint). In principle this could give better initial features than generic ImageNet weights.

However:

- The project **required a custom-collected dataset** (210 cup photos with manual annotations). Using a third-party pretrained segmentation model on top of a mandatory custom dataset could be seen as **not demonstrating independent dataset work**.
- Finding, verifying, and legally using a domain-matched checkpoint within the time budget was not feasible.
- **ImageNet transfer learning + a lightweight encoder** was the accepted compromise: it uses transfer learning honestly (pretrained features, custom head, custom data) without bypassing the dataset requirement.

### Extended fine-tuning we could not do (time constraint)

Due to the time limit, the following improvements were **not** attempted but would likely help:

- Longer training with lower learning rate after the initial 50 epochs
- Learning-rate warmup and cosine annealing instead of ReduceLROnPlateau
- Test-time augmentation (TTA) at inference
- Larger input resolution (384×384 or 512×512) — better for 12 MP source images but ~4× slower on CPU
- Cross-validation or ensemble of multiple checkpoints
- Hyperparameter search (batch size, loss weights, augmentation strength)

The best checkpoint was saved at **epoch 42** (`val_iou = 0.779`, `val_dice = 0.876`). Training stopped after epoch 50 via early stopping (no improvement for 8 consecutive epochs after epoch 42).

---

## Training configuration

| Parameter | Value |
|-----------|-------|
| Loss | 0.5 × Dice + 0.5 × BCE (with logits) |
| Optimizer | Adam, lr = 1×10⁻⁴ |
| Batch size | 4 |
| Max epochs | 50 |
| Early stopping | Patience 8 on `val_iou` |
| LR scheduler | ReduceLROnPlateau (factor 0.5, patience 4) |
| Device | CPU (`torch.set_num_threads(4)`) |
| Seed | 42 |

---

## Intended use

- Segment cups in phone-camera photos.
- Combined with a **Pakistani Rs.100 banknote** reference (see `measurement_report.md`), estimate cup width and height in millimeters.

## Out-of-scope / limitations

- Not trained for multi-class or multi-instance segmentation (all cups in one image merge into a single mask).
- Performance may degrade on cups very different from the training set (material, shape, lighting).
- CPU inference on 256×256 is fast; upsampling to 12 MP for measurement adds overhead.
- Model was not validated on a separate physical test set for mm accuracy until `ground_truth.csv` is filled.
