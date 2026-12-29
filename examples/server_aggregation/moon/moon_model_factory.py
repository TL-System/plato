"""
Model factory for MOON experiments.

Selects a MOON-compatible model (with projection head) based on the configured
trainer.model_name. Supports LeNet-5, ResNet and VGG.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from moon_model import Model as MoonLeNetModel

from plato.config import Config
from plato.models import resnet, vgg


def _resolve_model_name() -> str:
    trainer = getattr(Config(), "trainer", None)
    model_name = getattr(trainer, "model_name", None) if trainer else None
    if not isinstance(model_name, str):
        return "lenet5"
    normalized = model_name.lower().replace("-", "_")
    if normalized == "resnet18":
        return "resnet_18"
    if normalized == "vgg16":
        return "vgg_16"
    return normalized


def _resolve_num_classes(default: int = 10) -> int:
    parameters = getattr(Config(), "parameters", None)
    model = getattr(parameters, "model", None) if parameters else None
    num_classes = getattr(model, "num_classes", None) if model else None
    return int(num_classes) if isinstance(num_classes, int) else default


class MoonLeNetWithProjection(MoonLeNetModel):
    """LeNet-5 MOON model with config-driven class count."""

    def __init__(self, num_classes: int | None = None, projection_dim: int = 128, **_):
        if num_classes is None:
            num_classes = _resolve_num_classes(default=10)
        super().__init__(num_classes=num_classes, projection_dim=projection_dim)


class MoonResNetWithProjection(nn.Module):
    """ResNet backbone with a MOON projection head."""

    def __init__(self, num_classes: int | None = None, projection_dim: int = 128, **_):
        super().__init__()
        if num_classes is None:
            num_classes = _resolve_num_classes(default=10)
        model_name = _resolve_model_name()
        if not model_name.startswith("resnet_"):
            model_name = "resnet_18"
        self.base = resnet.Model.get(model_name=model_name, num_classes=num_classes)
        self.projection_head = nn.Sequential(
            nn.Linear(self.base.linear.in_features, projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim),
        )
        self.base.linear = nn.Identity()
        self.classifier = nn.Linear(projection_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_projection(x)[2]

    def forward_with_projection(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.base(x)
        projection = self.projection_head(features)
        return features, projection, self.classifier(projection)


class MoonVGGWithProjection(nn.Module):
    """VGG backbone with a MOON projection head."""

    def __init__(self, num_classes: int | None = None, projection_dim: int = 128, **_):
        super().__init__()
        if num_classes is None:
            num_classes = _resolve_num_classes(default=10)
        model_name = _resolve_model_name()
        if not model_name.startswith("vgg_"):
            model_name = "vgg_16"
        self.base = vgg.Model.get(model_name=model_name, num_classes=num_classes)
        self.projection_head = nn.Sequential(
            nn.Linear(self.base.fc.in_features, projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim),
        )
        self.base.fc = nn.Identity()
        self.classifier = nn.Linear(projection_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_projection(x)[2]

    def forward_with_projection(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.base(x)
        projection = self.projection_head(features)
        return features, projection, self.classifier(projection)


def resolve_moon_model() -> Any:
    """Return the MOON-compatible model class for the configured trainer model."""
    model_name = _resolve_model_name()
    if model_name.startswith("resnet_"):
        return MoonResNetWithProjection
    if model_name.startswith("vgg_"):
        return MoonVGGWithProjection
    return MoonLeNetWithProjection
