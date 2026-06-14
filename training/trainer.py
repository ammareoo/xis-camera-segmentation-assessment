"""Phase 6 — the training engine.

Features: encoder freeze/unfreeze schedule, Dice+BCE loss, full metric logging
(loss, IoU, Dice, precision, recall, F1), ReduceLROnPlateau scheduling, best-IoU
checkpointing, early stopping, automatic resume, per-epoch metrics CSV and a
JSON history for plotting.
"""
from __future__ import annotations

import csv
import logging
import os
import time
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.checkpoint import CheckpointManager
from training.losses import DiceBCELoss
from training.metrics import SegMetrics
from utils.io import ensure_dir, save_json

LOGGER = logging.getLogger("cupseg.trainer")

_METRIC_KEYS = ("iou", "dice", "precision", "recall", "f1")


class Trainer:
    """Coordinate optimization, validation, checkpointing and early stopping."""

    def __init__(self, model: torch.nn.Module, cfg, train_loader: DataLoader,
                 val_loader: DataLoader) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.criterion = DiceBCELoss(cfg.train.bce_weight, cfg.train.dice_weight)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(cfg.train.lr),
            weight_decay=float(cfg.train.weight_decay),
        )
        sch = cfg.train.scheduler
        self.scheduler = None
        if sch.get("enabled", True):
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode=sch.mode, factor=float(sch.factor),
                patience=int(sch.patience), min_lr=float(sch.min_lr),
            )

        self.monitor = cfg.train.monitor                 # e.g. "val_iou"
        self.monitor_mode = sch.get("mode", "max")
        self.threshold = float(cfg.eval.threshold)
        self.freeze_epochs = int(cfg.model.freeze_encoder_epochs)
        self.patience = int(cfg.train.early_stopping_patience)

        self.ckpt = CheckpointManager(cfg.paths.checkpoint_dir, monitor_mode=self.monitor_mode)
        self.history: Dict[str, List[float]] = {}
        self.start_epoch = 1
        self.epochs_without_improve = 0
        self.metrics_csv = os.path.join(cfg.paths.metrics_dir, "training_metrics.csv")
        ensure_dir(cfg.paths.metrics_dir)

        self._encoder_frozen = False
        if cfg.train.get("resume", True):
            self._maybe_resume()

    # ------------------------------------------------------------------ #
    def _maybe_resume(self) -> None:
        state = self.ckpt.load_last(map_location=self.cfg.device)
        if not state:
            return
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler and state.get("scheduler"):
            self.scheduler.load_state_dict(state["scheduler"])
        self.history = state.get("history", {})
        self.start_epoch = int(state.get("epoch", 0)) + 1
        self.ckpt.best_value = state.get("best_value")
        self.epochs_without_improve = int(state.get("epochs_without_improve", 0))
        LOGGER.info("Resumed at epoch %d (best %s=%s).",
                    self.start_epoch, self.monitor, self.ckpt.best_value)

    def _apply_freeze_schedule(self, epoch: int) -> None:
        want_frozen = epoch <= self.freeze_epochs
        if want_frozen and not self._encoder_frozen:
            self.model.freeze_encoder()
            self._encoder_frozen = True
            LOGGER.info("Encoder FROZEN for warm-up (epoch <= %d).", self.freeze_epochs)
        elif not want_frozen and self._encoder_frozen:
            self.model.unfreeze_encoder()
            self._encoder_frozen = False
            LOGGER.info("Encoder UNFROZEN for fine-tuning (epoch %d).", epoch)

    # ------------------------------------------------------------------ #
    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        self.model.train(train)
        metrics = SegMetrics(threshold=self.threshold)
        total_loss, n = 0.0, 0
        desc = "train" if train else "val"
        for images, masks in tqdm(loader, desc=desc, leave=False):
            images = images.to(self.device)
            masks = masks.to(self.device)
            with torch.set_grad_enabled(train):
                logits = self.model(images)
                loss = self.criterion(logits, masks)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
            total_loss += float(loss.detach()) * images.size(0)
            n += images.size(0)
            metrics.update(logits.detach(), masks)
        out = {"loss": total_loss / max(n, 1)}
        out.update(metrics.compute())
        return out

    def _log_row(self, epoch: int, tr: Dict[str, float], va: Dict[str, float], lr: float) -> None:
        row = {"epoch": epoch, "lr": lr,
               "train_loss": tr["loss"], "val_loss": va["loss"]}
        for k in _METRIC_KEYS:
            row[f"train_{k}"] = tr[k]
            row[f"val_{k}"] = va[k]
        for key, val in row.items():
            self.history.setdefault(key, []).append(val)

        write_header = not os.path.isfile(self.metrics_csv)
        with open(self.metrics_csv, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    # ------------------------------------------------------------------ #
    def fit(self) -> Dict[str, List[float]]:
        epochs = int(self.cfg.train.epochs)
        for epoch in range(self.start_epoch, epochs + 1):
            self._apply_freeze_schedule(epoch)
            t0 = time.time()
            tr = self._run_epoch(self.train_loader, train=True)
            va = self._run_epoch(self.val_loader, train=False)
            lr = self.optimizer.param_groups[0]["lr"]
            self._log_row(epoch, tr, va, lr)

            monitor_value = va[self.monitor.replace("val_", "")]
            if self.scheduler:
                self.scheduler.step(monitor_value)

            improved = self.ckpt.save(
                {
                    "epoch": epoch,
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                    "history": self.history,
                    "monitor": self.monitor,
                    "epochs_without_improve": self.epochs_without_improve,
                },
                monitor_value,
            )
            self.epochs_without_improve = 0 if improved else self.epochs_without_improve + 1

            LOGGER.info(
                "Epoch %02d/%d | %.1fs | train_loss=%.4f val_loss=%.4f | "
                "val_iou=%.4f dice=%.4f P=%.3f R=%.3f F1=%.3f | lr=%.1e%s",
                epoch, epochs, time.time() - t0, tr["loss"], va["loss"],
                va["iou"], va["dice"], va["precision"], va["recall"], va["f1"], lr,
                "  *best*" if improved else "",
            )

            save_json(self.history, os.path.join(self.cfg.paths.metrics_dir, "history.json"))

            if self.epochs_without_improve >= self.patience:
                LOGGER.info("Early stopping at epoch %d (no %s improvement for %d epochs).",
                            epoch, self.monitor, self.patience)
                break
        return self.history
