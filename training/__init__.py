"""Phase 6 — losses, metrics, checkpointing and the training loop."""
from .losses import DiceBCELoss, DiceLoss
from .metrics import SegMetrics, binary_stats
from .checkpoint import CheckpointManager
from .trainer import Trainer

__all__ = ["DiceBCELoss", "DiceLoss", "SegMetrics", "binary_stats",
           "CheckpointManager", "Trainer"]
