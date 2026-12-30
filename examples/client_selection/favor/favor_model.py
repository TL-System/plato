"""Two-layer CNN for MNIST used in the Favor paper (431,080 weights)."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """Two 5x5 convolutions (20 and 50 channels) with 2x2 pooling and 500 units."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 20, kernel_size=5, stride=1)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5, stride=1)
        self.fc1 = nn.Linear(4 * 4 * 50, 500)
        self.fc2 = nn.Linear(500, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2, 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def flatten_weights(weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Flatten a state dict into a deterministic 1D float32 CPU vector."""
    parts = [
        weights[name].detach().cpu().to(torch.float32).reshape(-1)
        for name in sorted(weights)
    ]
    return torch.cat(parts)
