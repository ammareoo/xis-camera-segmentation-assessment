"""Checkpoint saving / loading with best-metric tracking and auto-recovery."""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional

import torch

from utils.io import ensure_dir

LOGGER = logging.getLogger("cupseg.checkpoint")


class CheckpointManager:
    """Persist ``last.pth`` (for recovery) and ``best.pth`` (best monitor)."""

    def __init__(self, checkpoint_dir: str, monitor_mode: str = "max") -> None:
        self.dir = ensure_dir(checkpoint_dir)
        self.last_path = os.path.join(self.dir, "last.pth")
        self.best_path = os.path.join(self.dir, "best.pth")
        self.monitor_mode = monitor_mode
        self.best_value: Optional[float] = None

    def _is_better(self, value: float) -> bool:
        if self.best_value is None:
            return True
        return value > self.best_value if self.monitor_mode == "max" else value < self.best_value

    def save(self, state: Dict, monitor_value: float) -> bool:
        """Always write ``last.pth``; write ``best.pth`` when improved."""
        torch.save(state, self.last_path)
        improved = self._is_better(monitor_value)
        if improved:
            self.best_value = monitor_value
            state = dict(state)
            state["best_value"] = monitor_value
            torch.save(state, self.best_path)
            LOGGER.info("New best checkpoint (%s=%.4f) saved.", state.get("monitor", "metric"), monitor_value)
        return improved

    def load_last(self, map_location: str = "cpu") -> Optional[Dict]:
        if os.path.isfile(self.last_path):
            LOGGER.info("Resuming from %s", self.last_path)
            return torch.load(self.last_path, map_location=map_location, weights_only=False)
        return None

    def load_best(self, map_location: str = "cpu") -> Optional[Dict]:
        path = self.best_path if os.path.isfile(self.best_path) else self.last_path
        if os.path.isfile(path):
            return torch.load(path, map_location=map_location, weights_only=False)
        return None
