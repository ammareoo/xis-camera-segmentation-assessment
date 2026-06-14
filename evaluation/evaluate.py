"""Phase 7 — evaluate a trained model on a split.

Produces: IoU, Dice, precision, recall, F1; a pixel confusion matrix; per-split
metrics CSV; qualitative overlay samples; and (re)plots training curves from the
saved history.
"""
from __future__ import annotations

import csv
import logging
import os
from typing import Dict

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from calibration.calibrate import CameraCalibrator
from dataset.seg_dataset import CupSegmentationDataset
from models.unet import build_model
from training.checkpoint import CheckpointManager
from training.metrics import SegMetrics
from preprocessing.transforms import denormalize_for_view
from utils.io import ensure_dir, load_json, save_json
from utils.visualize import make_triptych, plot_confusion_matrix, plot_curves

LOGGER = logging.getLogger("cupseg.eval")


def _load_best_model(cfg):
    model = build_model(cfg)
    ckpt = CheckpointManager(cfg.paths.checkpoint_dir, monitor_mode="max")
    state = ckpt.load_best(map_location=cfg.device)
    if state is None:
        raise FileNotFoundError("No checkpoint found. Train the model first.")
    model.load_state_dict(state["model"])
    model.to(cfg.device).eval()
    LOGGER.info("Loaded best model (epoch %s).", state.get("epoch"))
    return model


def evaluate_split(cfg, split: str = "test") -> Dict[str, float]:
    torch.set_num_threads(int(cfg.num_threads))
    calib = CameraCalibrator(cfg.paths.calib_dir)
    if cfg.calibration.enabled:
        calib.load()

    model = _load_best_model(cfg)
    ds = CupSegmentationDataset(cfg, split, augment=False, calibrator=calib)
    loader = DataLoader(ds, batch_size=int(cfg.train.batch_size), shuffle=False)

    threshold = float(cfg.eval.threshold)
    metrics = SegMetrics(threshold=threshold)
    device = torch.device(cfg.device)

    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            metrics.update(logits, masks.to(device))

    result = metrics.compute()
    LOGGER.info("[%s] IoU=%.4f Dice=%.4f P=%.4f R=%.4f F1=%.4f",
                split, result["iou"], result["dice"], result["precision"],
                result["recall"], result["f1"])

    # Persist metrics (JSON + CSV).
    ensure_dir(cfg.paths.metrics_dir)
    save_json({split: result}, os.path.join(cfg.paths.metrics_dir, f"metrics_{split}.json"))
    csv_path = os.path.join(cfg.paths.metrics_dir, "evaluation_metrics.csv")
    write_header = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(["split", "iou", "dice", "precision", "recall", "f1"])
        writer.writerow([split] + [f"{result[k]:.6f}" for k in
                                   ("iou", "dice", "precision", "recall", "f1")])

    # Confusion matrix plot.
    cm_path = os.path.join(cfg.paths.metrics_dir, f"confusion_matrix_{split}.png")
    plot_confusion_matrix(metrics.confusion_matrix(), cm_path)

    # Qualitative overlays.
    _save_qualitative(cfg, model, ds, split, threshold)

    # Re-plot training curves if history exists.
    hist_path = os.path.join(cfg.paths.metrics_dir, "history.json")
    if os.path.isfile(hist_path):
        plot_curves(load_json(hist_path),
                    os.path.join(cfg.paths.metrics_dir, "training_curves.png"),
                    keys=[("Loss", "loss"), ("IoU", "iou"), ("Dice", "dice")])

    return result


def _save_qualitative(cfg, model, ds, split: str, threshold: float) -> None:
    out_dir = ensure_dir(os.path.join(cfg.paths.predictions_dir, split))
    n = min(int(cfg.eval.num_qualitative_samples), len(ds))
    device = torch.device(cfg.device)
    pp = cfg.preprocessing
    for i in range(n):
        image_tensor, mask_tensor = ds[i]
        with torch.no_grad():
            prob = torch.sigmoid(model(image_tensor.unsqueeze(0).to(device)))[0, 0].cpu().numpy()
        pred = (prob >= threshold).astype(np.uint8)
        rgb = denormalize_for_view(image_tensor.numpy(), pp.use_imagenet_norm,
                                   pp.imagenet_mean, pp.imagenet_std)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gt = mask_tensor[0].numpy().astype(np.uint8)
        triptych = make_triptych(bgr, gt, pred)
        cv2.imwrite(os.path.join(out_dir, f"{i:03d}_{ds.file_name(i)}.png"), triptych)
    LOGGER.info("Saved %d qualitative overlays -> %s", n, out_dir)
