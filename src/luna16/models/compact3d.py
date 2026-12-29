"""Compact 3D CNN baseline for low-resource candidate classification.

Architecture (predeclared widths [24, 48, 96, 192]):
- 4 stages of [Conv3d(3x3x3) -> BN -> ReLU -> MaxPool3d(2)]
- Global average pooling -> Dropout -> Linear(192, num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Compact3DCNN(nn.Module):
    """Lightweight 4-stage 3D CNN returning raw logits of shape (B, num_classes)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        dropout: float = 0.2,
        widths: tuple[int, int, int, int] = (24, 48, 96, 192),
    ) -> None:
        super().__init__()
        blocks = []
        current = in_channels
        for width in widths:
            blocks.append(
                nn.Sequential(
                    nn.Conv3d(current, width, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm3d(width),
                    nn.ReLU(inplace=True),
                    nn.MaxPool3d(kernel_size=2, stride=2),
                )
            )
            current = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(current, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))
