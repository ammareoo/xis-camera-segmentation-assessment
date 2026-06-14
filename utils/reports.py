"""Phase 11 — refresh dynamic sections of project documentation.

Static narrative docs (model choice, preprocessing guide, architecture, etc.)
are maintained as hand-written files in ``docs/``.  This module only
**updates sections that depend on run artifacts** (calibration error, training
metrics, measurement validation results).
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from utils.io import ensure_dir, load_json

LOGGER = logging.getLogger("cupseg.reports")

# Hand-written docs that must NOT be overwritten by auto-generation.
_STATIC_DOCS = frozenset({
    "preprocessing.md",
    "model_card.md",
    "architecture.md",
    "setup_guide.md",
    "assumptions_limitations_future_work.md",
    "dataset_card.md",
    "measurement_report.md",
    "calibration_report.md",
    "training_report.md",
})


def _safe_load(path: str) -> Optional[dict]:
    try:
        return load_json(path) if os.path.isfile(path) else None
    except Exception:  # pragma: no cover
        return None


def _write(docs_dir: str, name: str, text: str) -> None:
    path = os.path.join(docs_dir, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text.strip() + "\n")
    LOGGER.info("Wrote %s", path)


def _calibration_report(cfg, docs_dir: str) -> None:
    data = _safe_load(os.path.join(cfg.paths.calib_dir, "reprojection_error.json"))
    if not data:
        body = "Calibration has not been run yet. Run `python run.py calibrate`."
    else:
        body = (
            f"| Parameter | Value |\n|-----------|-------|\n"
            f"| Board inner corners | {data.get('board_inner_corners')} |\n"
            f"| Calibration images used | {data.get('num_images_used')} |\n"
            f"| Calibration frame size | {data.get('calibration_image_size')} px |\n"
            f"| **Mean reprojection error** | **{data.get('mean_reprojection_error_px'):.4f} px** |\n"
            f"| RMS reprojection error | {data.get('rms_reprojection_error_px'):.4f} px |\n"
        )
    _write(docs_dir, "live_calibration.md", f"# Live Calibration Metrics\n\n{body}")


def _training_report(cfg, docs_dir: str) -> None:
    hist = _safe_load(os.path.join(cfg.paths.metrics_dir, "history.json"))
    if not hist or not hist.get("val_iou"):
        body = "Training has not been run yet. Run `python run.py train`."
    else:
        best_iou = max(hist["val_iou"])
        best_ep = hist["val_iou"].index(best_iou) + 1
        best_dice = hist["val_dice"][best_ep - 1] if hist.get("val_dice") else 0
        best_p = hist["val_precision"][best_ep - 1] if hist.get("val_precision") else 0
        best_r = hist["val_recall"][best_ep - 1] if hist.get("val_recall") else 0
        best_f1 = hist["val_f1"][best_ep - 1] if hist.get("val_f1") else 0
        body = (
            "## Live training results (auto-generated)\n\n"
            "| Metric | Best value | Epoch |\n|--------|-----------|-------|\n"
            f"| **Validation IoU** | **{best_iou:.4f}** | {best_ep} |\n"
            f"| Validation Dice | {best_dice:.4f} | {best_ep} |\n"
            f"| Validation Precision | {best_p:.3f} | {best_ep} |\n"
            f"| Validation Recall | {best_r:.3f} | {best_ep} |\n"
            f"| Validation F1 | {best_f1:.3f} | {best_ep} |\n"
            f"| Epochs completed | {len(hist['val_iou'])} / {cfg.train.epochs} |\n\n"
            "### Configuration\n\n"
            f"- Architecture: MobileNetV2-UNet (~4.45M params, ImageNet encoder)\n"
            f"- Loss: {cfg.train.dice_weight}×Dice + {cfg.train.bce_weight}×BCE\n"
            f"- Optimizer: Adam, lr={cfg.train.lr}, batch={cfg.train.batch_size}\n"
            f"- Encoder frozen: epochs 1–{cfg.model.freeze_encoder_epochs}\n"
            f"- Device: {cfg.device} (i5-8265U / 8 GB target)\n"
            f"- Early stopping patience: {cfg.train.early_stopping_patience}\n\n"
            "### Artifacts\n\n"
            "- `outputs/checkpoints/best.pth`\n"
            "- `outputs/metrics/training_metrics.csv`\n"
            "- `outputs/metrics/training_curves.png`\n\n"
            "For full context (why this model, time constraints, future work), "
            "see `model_card.md` and `assumptions_limitations_future_work.md`.\n"
        )
    _write(docs_dir, "live_training.md", f"# Live Training Metrics\n\n{body}")


def _measurement_validation_snippet(cfg, docs_dir: str) -> None:
    """Append live validation numbers to measurement_report if ground truth exists."""
    summ = _safe_load(os.path.join(cfg.paths.measurement_dir, "measurement_validation_summary.json"))
    if not summ or "width" not in summ:
        return
    w, h = summ["width"], summ["height"]
    snippet = (
        f"\n\n---\n\n## Live validation results (auto-generated)\n\n"
        f"Samples: {summ['num_samples']}\n\n"
        "| Dimension | MAE (mm) | MPE (%) | RMSE (mm) | Max err (mm) |\n"
        "|---|---|---|---|---|\n"
        f"| Width | {w['MAE_mm']:.2f} | {w['MPE_pct']:.1f} | {w['RMSE_mm']:.2f} | {w['MaxError_mm']:.2f} |\n"
        f"| Height | {h['MAE_mm']:.2f} | {h['MPE_pct']:.1f} | {h['RMSE_mm']:.2f} | {h['MaxError_mm']:.2f} |\n"
    )
    path = os.path.join(docs_dir, "measurement_report.md")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            content = fh.read()
        if "## Live validation results" in content:
            content = content.split("---\n\n## Live validation results")[0].rstrip()
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(snippet)
        LOGGER.info("Appended validation metrics to measurement_report.md")


def generate_all_reports(cfg) -> None:
    """Refresh dynamic doc sections from run artifacts.

    Hand-written narrative docs (``preprocessing.md``, ``model_card.md``, etc.)
    are **not** overwritten.
    """
    docs_dir = ensure_dir(cfg.paths.docs_dir)
    _calibration_report(cfg, docs_dir)
    _training_report(cfg, docs_dir)
    _measurement_validation_snippet(cfg, docs_dir)
    LOGGER.info(
        "Dynamic reports updated in %s. Static docs (%s) left unchanged.",
        docs_dir, ", ".join(sorted(_STATIC_DOCS)),
    )
