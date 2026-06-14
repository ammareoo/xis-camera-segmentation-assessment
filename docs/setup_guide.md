# Setup Guide

## Prerequisites

- **Python 3.10+** (tested on 3.13)
- **Windows 10/11** (PowerShell)
- **~2 GB disk space** for dependencies + cached data
- **No GPU required** — entire pipeline runs on CPU

### Target hardware (what this project was built for)

| Component | Specification |
|-----------|---------------|
| CPU | Intel Core i5-8265U (8th gen) |
| RAM | 8 GB |
| GPU | Intel UHD 620 (unused) |
| Expected training time | ~1 hour for 50 epochs |

---

## Installation

```powershell
cd cup_dataset_coco_segmentation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Run the full pipeline (in order)

```powershell
# Phase 1 — Camera calibration (checkerboard images required)
python run.py calibrate

# Phases 2–3 — Parse COCO, undistort, resize, cache (run once)
python run.py preprocess

# Phases 4–6 — Train MobileNetV2-UNet (~53 min on i5/CPU)
python run.py train

# Phase 7 — Evaluate on valid + test splits
python run.py eval --split valid test

# Phase 8 — Inference on a single image or folder
python run.py infer --image path\to\image.jpg

# Phase 9 — Measure cup in mm (Rs.100 note must be visible)
python run.py measure --image path\to\image.jpg

# Phase 10 — Validate mm accuracy (needs ground_truth.csv filled)
python run.py validate

# Phase 11 — Regenerate documentation
python run.py docs
```

Or run calibration → preprocess → train → eval → docs in one command:

```powershell
python run.py all
```

---

## Configuration

Everything is controlled by **`config.yaml`**. Key sections:

| Section | Controls |
|---------|----------|
| `calibration` | Checkerboard path, board size, undistortion |
| `preprocessing` | Image size (256), normalization, cache |
| `augment` | Training augmentation strengths |
| `model` | Architecture, encoder freeze epochs |
| `train` | Batch size, lr, epochs, early stopping |
| `measurement` | Rs.100 note dimensions (139×65 mm), scale mode |

---

## Documentation index

| Document | Contents |
|----------|----------|
| [architecture.md](architecture.md) | System overview, data flow, module map |
| [preprocessing.md](preprocessing.md) | **Detailed preprocessing pipeline** |
| [model_card.md](model_card.md) | Model choice rationale, transfer learning, constraints |
| [dataset_card.md](dataset_card.md) | Dataset splits, annotation format |
| [calibration_report.md](calibration_report.md) | Calibration results |
| [training_report.md](training_report.md) | Training metrics, best checkpoint |
| [measurement_report.md](measurement_report.md) | Rs.100 banknote scale, mm pipeline |
| [assumptions_limitations_future_work.md](assumptions_limitations_future_work.md) | Honest scope, time limits, future work |

---

## What you still need to provide

1. **Checkerboard photos** from the same phone as the cups (optional but recommended — path in `config.yaml`).
2. **`measurement/ground_truth.csv`** — caliper width/height (mm) for ≥10 test cups with the Rs.100 note visible.
