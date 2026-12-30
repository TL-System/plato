"""The LeNet-5 model for PyTorch.

Reference:

Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. "Gradient-based learning applied to
document recognition." Proceedings of the IEEE, November 1998.
"""

from typing import Any, cast

import torch.nn.functional as F
from torch import Tensor, nn


class Model(nn.Module):
    """The LeNet-5 model.

    :param num_classes: The number of classes. The default value is 10.
    """

    def __init__(self, num_classes: int = 10, cut_layer=None):
        super().__init__()
        self.cut_layer = cast(Any, cut_layer)

        # We pad the image to get an input size of 32x32 as for the
        # original network in the LeCun paper
        self.conv1 = nn.Conv2d(
            in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2, bias=True
        )
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(
            in_channels=6,
            out_channels=16,
            kernel_size=5,
            stride=1,
            padding=0,
            bias=True,
        )
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(
            in_channels=16, out_channels=120, kernel_size=5, bias=True
        )
        self.relu3 = nn.ReLU()
        self.fc4 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc5 = nn.Linear(84, num_classes)

        self.layers = [
            "conv1", "relu1", "pool1", "conv2", "relu2", "pool2",
            "conv3", "relu3", "flatten", "fc4", "relu4", "fc5",
        ]

    def flatten(self, x):
        """Flatten the tensor."""
        return x.flatten(1)

    def forward(self, x):
        """Train the back of a split model or run the whole classifier."""
        if self.training and self.cut_layer is not None:
            return self.forward_from(x)
        return self._classify(x, 0)

    def forward_to(self, x):
        """Run through the cut layer."""
        for name in self.layers[: self.layers.index(self.cut_layer) + 1]:
            x = getattr(self, name)(x)
        return x

    def forward_from(self, x: Tensor) -> Tensor:
        """Classify the activations received at the cut."""
        return self._classify(x, self.layers.index(self.cut_layer) + 1)

    def _classify(self, x, start):
        for name in self.layers[start:]:
            x = getattr(self, name)(x)
        return F.log_softmax(x, dim=1)
