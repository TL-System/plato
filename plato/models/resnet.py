"""
The ResNet model (for the CIFAR-10 dataset only).

Reference:

https://github.com/kuangliu/pytorch-cifar/blob/master/models/resnet.py
"""

from typing import Any, cast

import torch.nn as nn
import torch.nn.functional as F

_MODEL_NAMES = ("resnet_18", "resnet_34", "resnet_50", "resnet_101", "resnet_152")


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, self.expansion * planes, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.shortcut(x))


class Model(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, cut_layer=None):
        super().__init__()

        self.in_planes = cast(Any, 64)

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

        self.layers = ["conv1", "bn1", "relu", "layer1", "layer2", "layer3", "layer4"]
        self.cut_layer = cast(Any, cut_layer)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        return self._classify(x, 0)

    def forward_to(self, x):
        """Run through the cut layer."""
        for name in self.layers[: self.layers.index(self.cut_layer) + 1]:
            x = getattr(self, name)(x)
        return x

    def forward_from(self, x):
        """Classify the activations received at the cut."""
        return self._classify(x, self.layers.index(self.cut_layer) + 1)

    def _classify(self, x, start):
        for name in self.layers[start:]:
            x = getattr(self, name)(x)
        return self.linear(F.avg_pool2d(x, 4).flatten(1))

    @staticmethod
    def is_valid_model_type(model_type):
        return model_type in _MODEL_NAMES

    @staticmethod
    def get(model_name=None, num_classes=None, cut_layer=None, **kwargs):
        """Returns a suitable ResNet model according to its type."""
        if not isinstance(model_name, str):
            raise ValueError("A valid ResNet model name must be provided.")

        if not Model.is_valid_model_type(model_name):
            raise ValueError(
                f"No such ResNet model: {model_name}. "
                f"Supported: {', '.join(_MODEL_NAMES)}."
            )

        resnet_type = int(model_name.split("_")[1])

        if num_classes is None:
            num_classes = 10

        if resnet_type == 18:
            return Model(BasicBlock, [2, 2, 2, 2], num_classes, cut_layer)
        elif resnet_type == 34:
            return Model(BasicBlock, [3, 4, 6, 3], num_classes, cut_layer)
        elif resnet_type == 50:
            return Model(Bottleneck, [3, 4, 6, 3], num_classes, cut_layer)
        elif resnet_type == 101:
            return Model(Bottleneck, [3, 4, 23, 3], num_classes, cut_layer)
        elif resnet_type == 152:
            return Model(Bottleneck, [3, 8, 36, 3], num_classes, cut_layer)

        return None
