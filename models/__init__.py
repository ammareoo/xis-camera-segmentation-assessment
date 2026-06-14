"""Phase 5 — segmentation model."""
from .unet import MobileNetV2UNet, build_model

__all__ = ["MobileNetV2UNet", "build_model"]
