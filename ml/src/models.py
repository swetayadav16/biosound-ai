"""Model architectures for BioSound AI (4-block CNN baseline and EfficientNet-B0)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Standard 2D Conv -> BatchNorm -> ReLU -> MaxPool block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BaselineCNN(nn.Module):
    """4-block 2D CNN outputting raw multi-label logits for `BCEWithLogitsLoss`."""

    def __init__(self, num_classes: int = 16, drop_rate: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=drop_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=drop_rate * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        pooled = self.pool(feats)
        return self.classifier(pooled)


def build_model(
    arch: str,
    num_classes: int = 16,
    *,
    pretrained: bool = True,
    drop_rate: float = 0.3,
) -> nn.Module:
    """Instantiate either `cnn_baseline` or `efficientnet_b0` outputting raw logits."""
    normalized = arch.strip().lower()
    if normalized == "cnn_baseline":
        return BaselineCNN(num_classes=num_classes, drop_rate=drop_rate)

    if normalized == "efficientnet_b0":
        try:
            import timm  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "`timm` is required for efficientnet_b0. Install via `pip install -r ml/requirements-train.txt`."
            ) from exc

        return timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            in_chans=1,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )

    raise ValueError(f"Unsupported architecture '{arch}'. Expected 'cnn_baseline' or 'efficientnet_b0'.")
