"""Depthwise-separable 3D CNN for parameter- and compute-efficient scoring.

Architecture (predeclared widths [32, 64, 128, 256]):
- Standard 3D stem Conv3d(in_channels, 32, k=3, s=2, p=1) -> BN -> ReLU
- 4 stages of DepthwiseSeparableBlock3D (depthwise 3x3x3 + pointwise 1x1x1)
- Global average pooling -> Dropout -> Linear(256, num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DepthwiseSeparableBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv3d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm3d(in_channels)
        self.pointwise = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.pw_bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.dw_bn(self.depthwise(x)))
        x = self.relu(self.pw_bn(self.pointwise(x)))
        return x


class DepthwiseSeparable3DCNN(nn.Module):
    """Factored 3D CNN returning raw logits of shape (B, num_classes)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        dropout: float = 0.2,
        widths: tuple[int, int, int, int] = (32, 64, 128, 256),
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, widths[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(widths[0]),
            nn.ReLU(inplace=True),
        )
        stages = []
        current = widths[0]
        for width in widths:
            stages.append(DepthwiseSeparableBlock3D(current, width, stride=2))
            current = width
        self.stages = nn.Sequential(*stages)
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
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))
