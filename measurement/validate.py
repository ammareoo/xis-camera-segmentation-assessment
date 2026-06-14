"""Phase 10 — validate predicted measurements against physical ground truth.

Reads a CSV of caliper-measured cups, runs the measurement pipeline on each,
and reports MAE, Mean Percentage Error, RMSE and Max Error. Produces an error
table CSV plus a histogram and a predicted-vs-actual scatter plot.

Ground-truth CSV columns::

    file_name,gt_width_mm,gt_height_mm
"""
from __future__ import annotations

import csv
import logging
import os
from typing import Dict, List, Optional

import numpy as np

from measurement.measure import MeasurementPipeline
from utils.io import ensure_dir, save_json

LOGGER = logging.getLogger("cupseg.validate")


def _find_image(cfg, file_name: str) -> Optional[str]:
    for key in ("test_dir", "valid_dir", "train_dir"):
        candidate = os.path.join(cfg.paths.project_root, cfg.paths[key], file_name)
        if os.path.isfile(candidate):
            return candidate
    return None


def _error_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    err = pred - gt
    abs_err = np.abs(err)
    valid = gt > 0
    mpe = float(np.mean(abs_err[valid] / gt[valid]) * 100) if valid.any() else float("nan")
    return {
        "MAE_mm": float(np.mean(abs_err)),
        "MPE_pct": mpe,
        "RMSE_mm": float(np.sqrt(np.mean(err ** 2))),
        "MaxError_mm": float(np.max(abs_err)),
    }


def validate_measurements(cfg) -> Dict:
    csv_path = cfg.measurement.ground_truth_csv
    if not os.path.isfile(csv_path):
        LOGGER.warning("Ground-truth CSV not found: %s. Skipping validation.", csv_path)
        return {"status": "skipped", "reason": f"missing {csv_path}"}

    pipeline = MeasurementPipeline(cfg)
    rows: List[Dict] = []
    pw, ph, gw, gh = [], [], [], []

    with open(csv_path, newline="", encoding="utf-8") as fh:
        for entry in csv.DictReader(fh):
            file_name = entry["file_name"].strip()
            if not file_name or file_name.startswith("#"):
                continue
            image_path = _find_image(cfg, file_name)
            if image_path is None:
                LOGGER.warning("Image not found for %s; skipping.", file_name)
                continue
            rec = pipeline.measure(image_path, save=True)
            m = rec["measurement"]
            if not m.get("detected") or "width_mm" not in m:
                LOGGER.warning("No mm measurement for %s (scale/mask failed).", file_name)
                continue
            gt_w, gt_h = float(entry["gt_width_mm"]), float(entry["gt_height_mm"])
            rows.append({
                "file_name": file_name,
                "pred_width_mm": m["width_mm"], "gt_width_mm": gt_w,
                "pred_height_mm": m["height_mm"], "gt_height_mm": gt_h,
                "width_abs_err_mm": round(abs(m["width_mm"] - gt_w), 2),
                "height_abs_err_mm": round(abs(m["height_mm"] - gt_h), 2),
            })
            pw.append(m["width_mm"]); gw.append(gt_w)
            ph.append(m["height_mm"]); gh.append(gt_h)

    if not rows:
        LOGGER.warning("No valid measurement samples produced.")
        return {"status": "no_samples"}

    out_dir = ensure_dir(cfg.paths.measurement_dir)
    table_path = os.path.join(out_dir, "measurement_error_table.csv")
    with open(table_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    pw, ph, gw, gh = map(np.asarray, (pw, ph, gw, gh))
    summary = {
        "num_samples": len(rows),
        "width": _error_metrics(pw, gw),
        "height": _error_metrics(ph, gh),
        "overall": _error_metrics(np.concatenate([pw, ph]), np.concatenate([gw, gh])),
    }
    save_json(summary, os.path.join(out_dir, "measurement_validation_summary.json"))
    _plot_histogram(pw - gw, ph - gh, os.path.join(out_dir, "error_histogram.png"))
    _plot_scatter(pw, gw, ph, gh, os.path.join(out_dir, "pred_vs_actual_scatter.png"))

    LOGGER.info("Validation on %d samples | width MAE=%.2fmm MPE=%.1f%% | height MAE=%.2fmm MPE=%.1f%%",
                len(rows), summary["width"]["MAE_mm"], summary["width"]["MPE_pct"],
                summary["height"]["MAE_mm"], summary["height"]["MPE_pct"])
    if len(rows) < 10:
        LOGGER.warning("Only %d samples; the spec recommends >= 10 for validation.", len(rows))
    return summary


def _plot_histogram(width_err: np.ndarray, height_err: np.ndarray, out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(width_err, bins=12, alpha=0.6, label="width error (mm)")
    ax.hist(height_err, bins=12, alpha=0.6, label="height error (mm)")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Predicted - Actual (mm)")
    ax.set_ylabel("count")
    ax.set_title("Measurement Error Distribution")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def _plot_scatter(pw, gw, ph, gh, out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(gw, pw, label="width", alpha=0.7)
    ax.scatter(gh, ph, label="height", alpha=0.7)
    lo = float(min(gw.min(), gh.min(), pw.min(), ph.min()))
    hi = float(max(gw.max(), gh.max(), pw.max(), ph.max()))
    ax.plot([lo, hi], [lo, hi], "k--", label="ideal")
    ax.set_xlabel("Actual (mm)"); ax.set_ylabel("Predicted (mm)")
    ax.set_title("Predicted vs Actual")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)
