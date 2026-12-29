"""
The LeNet model used in the Zhu's implementation.

Reference:
Zhu et al., "Deep Leakage from Gradients," in the Proceedings of NeurIPS 2019.
https://github.com/mit-han-lab/dlg
"""

import torch.nn as nn

from plato.config import Config


class Model(nn.Module):
    """The LeNet model."""

    def __init__(self, num_classes: int | None = None) -> None:
        super().__init__()
        config = Config()
        if num_classes is None:
            num_classes = config.parameters.model.num_classes
        act = nn.Sigmoid
        dataset = getattr(config.data, "dataset_name", config.data.datasource)
        if dataset in ["MNIST", "EMNIST", "FashionMNIST"]:
            in_channel = 1
            in_size = 588
        elif dataset in ["CIFAR10", "CIFAR100"]:
            in_channel = 3
            in_size = 768
        else:
            raise ValueError(f"LeNet does not know the image size of {dataset}.")

        self.body = nn.Sequential(
            nn.Conv2d(in_channel, 12, kernel_size=5, padding=5 // 2, stride=2),
            act(),
            nn.Conv2d(12, 12, kernel_size=5, padding=5 // 2, stride=2),
            act(),
            nn.Conv2d(12, 12, kernel_size=5, padding=5 // 2, stride=1),
            act(),
        )
        self.fc = nn.Sequential(nn.Linear(in_size, num_classes))

    def forward(self, x):
        """Model forwarding."""
        out = self.body(x)
        out = out.view(out.size(0), -1)
        out = self.fc(out)

        return out

    def forward_feature(self, x):
        """Model forwarding returning intermediate feature."""
        out = self.body(x)
        feature = out.view(out.size(0), -1)
        out = self.fc(feature)

        return out, feature
