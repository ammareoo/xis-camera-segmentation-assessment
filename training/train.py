"""Phase 6 entry point — wire datasets, model and Trainer together."""
from __future__ import annotations

import logging
import os

import torch
from torch.utils.data import DataLoader

from calibration.calibrate import CameraCalibrator
from dataset.seg_dataset import CupSegmentationDataset
from models.unet import build_model
from training.trainer import Trainer
from utils.visualize import plot_curves

LOGGER = logging.getLogger("cupseg.train")


def _load_calibrator(cfg) -> CameraCalibrator:
    calib = CameraCalibrator(cfg.paths.calib_dir)
    if cfg.calibration.enabled and calib.load():
        LOGGER.info("Loaded calibration from %s", cfg.paths.calib_dir)
    else:
        LOGGER.warning("Calibration not loaded; images will not be undistorted.")
    return calib


def run_training(cfg) -> dict:
    torch.set_num_threads(int(cfg.num_threads))
    calib = _load_calibrator(cfg)

    train_ds = CupSegmentationDataset(cfg, "train", augment=True, calibrator=calib)
    val_ds = CupSegmentationDataset(cfg, "valid", augment=False, calibrator=calib)

    train_loader = DataLoader(
        train_ds, batch_size=int(cfg.train.batch_size), shuffle=True,
        num_workers=int(cfg.train.num_workers), drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg.train.batch_size), shuffle=False,
        num_workers=int(cfg.train.num_workers), drop_last=False,
    )

    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    LOGGER.info("Model built: %s (%.2fM params).", cfg.model.arch, n_params / 1e6)

    trainer = Trainer(model, cfg, train_loader, val_loader)
    history = trainer.fit()

    # Training curves (Phase 7 plots).
    curves_path = os.path.join(cfg.paths.metrics_dir, "training_curves.png")
    plot_curves(history, curves_path, keys=[("Loss", "loss"), ("IoU", "iou"), ("Dice", "dice")])
    LOGGER.info("Saved training curves -> %s", curves_path)
    return history
