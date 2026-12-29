"""Predeclared 3D binary nodule-candidate classifiers for Track B (LUNA16)."""

from __future__ import annotations

import torch.nn as nn

from .compact3d import Compact3DCNN
from .depthwise3d import DepthwiseSeparable3DCNN
from .resnet3d import ResNet3D18

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "resnet3d18": ResNet3D18,
    "compact3d": Compact3DCNN,
    "depthwise3d": DepthwiseSeparable3DCNN,
}


def build_model(
    name: str,
    *,
    in_channels: int = 1,
    num_classes: int = 2,
    dropout: float = 0.2,
) -> nn.Module:
    """Instantiate a predeclared 3D candidate classifier by registry name."""
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model {name!r}. Expected one of: {sorted(MODEL_REGISTRY)}."
        )
    if num_classes != 2:
        raise ValueError(
            "Track B candidate classification is strictly binary (num_classes=2)."
        )
    return MODEL_REGISTRY[key](
        in_channels=in_channels,
        num_classes=num_classes,
        dropout=dropout,
    )


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for efficiency reporting."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable}


__all__ = [
    "Compact3DCNN",
    "DepthwiseSeparable3DCNN",
    "MODEL_REGISTRY",
    "ResNet3D18",
    "build_model",
    "count_parameters",
]
