"""Phase 5 — U-Net with a torchvision MobileNetV2 encoder.

* Encoder: ``torchvision.models.mobilenet_v2`` (ImageNet-pretrained), split into
  five stages whose feature maps feed the decoder skip connections.
* Decoder: standard U-Net up-blocks (bilinear upsample -> concat skip ->
  double conv) that progressively recover spatial detail.
* Output: a single-channel map. The model returns **logits** for numerically
  stable training (BCEWithLogits + Dice); apply ``sigmoid`` for probabilities
  at inference (see :meth:`MobileNetV2UNet.predict_proba`).

The encoder can be frozen for the first few epochs and then unfrozen for
fine-tuning (see :meth:`freeze_encoder` / :meth:`unfreeze_encoder`).
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(conv -> BN -> ReLU) x 2."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Upsample, concatenate the skip feature, then double-conv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, out_ch, 1)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.reduce(x)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class MobileNetV2UNet(nn.Module):
    """U-Net segmentation network with a MobileNetV2 backbone."""

    # MobileNetV2 stage boundaries (torchvision ``features`` indices) and the
    # channel counts at each skip/bottleneck tap.
    _STAGE_SLICES = ((0, 2), (2, 4), (4, 7), (7, 14), (14, 19))
    _SKIP_CHANNELS = (16, 24, 32, 96)        # s1..s4
    _BOTTLENECK_CHANNELS = 1280              # s5

    def __init__(self, num_classes: int = 1, pretrained: bool = True,
                 decoder_channels: Sequence[int] = (256, 128, 64, 32, 16)) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        features = backbone.features

        self.stages = nn.ModuleList(
            [nn.Sequential(*[features[i] for i in range(a, b)]) for a, b in self._STAGE_SLICES]
        )

        d = list(decoder_channels)
        s1, s2, s3, s4 = self._SKIP_CHANNELS
        self.up1 = UpBlock(self._BOTTLENECK_CHANNELS, s4, d[0])  # 8 -> 16
        self.up2 = UpBlock(d[0], s3, d[1])                       # 16 -> 32
        self.up3 = UpBlock(d[1], s2, d[2])                       # 32 -> 64
        self.up4 = UpBlock(d[2], s1, d[3])                       # 64 -> 128
        self.up5 = UpBlock(d[3], 0, d[4])                        # 128 -> 256 (no skip)
        self.head = nn.Conv2d(d[4], num_classes, kernel_size=1)

    # -- encoder control ------------------------------------------------ #
    def freeze_encoder(self) -> None:
        for stage in self.stages:
            for p in stage.parameters():
                p.requires_grad = False

    def unfreeze_encoder(self) -> None:
        for stage in self.stages:
            for p in stage.parameters():
                p.requires_grad = True

    # -- forward -------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        s1, s2, s3, s4, bottleneck = skips
        x = self.up1(bottleneck, s4)
        x = self.up2(x, s3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)
        x = self.up5(x, None)
        return self.head(x)  # logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Sigmoid probabilities for inference."""
        return torch.sigmoid(self.forward(x))


def build_model(cfg) -> MobileNetV2UNet:
    """Instantiate the model from the ``model`` config block."""
    return MobileNetV2UNet(
        num_classes=int(cfg.model.classes),
        pretrained=bool(cfg.model.encoder_pretrained),
        decoder_channels=cfg.model.decoder_channels,
    )
