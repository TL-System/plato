"""
The Multi-Layer Perception model for PyTorch.
The model follows the previous work to use tanh as activation
Reference: https://www.comp.nus.edu.sg/~reza/files/Shokri-SP2019.pdf
"""

import torch.nn as nn

from plato.config import Config


class Model(nn.Module):
    """The Multi-Layer Perception model.

    Arguments:
        num_classes (int): The number of classes. Default: 10.
    """

    def __init__(self, input_dim=600, num_classes=10):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(input_dim, 1024), nn.Tanh())

        self.fc2 = nn.Sequential(nn.Linear(1024, 512), nn.Tanh())

        self.fc3 = nn.Sequential(
            nn.Linear(512, 256),
            nn.Tanh(),
        )

        self.fc4 = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
        )

        self.fc5 = nn.Linear(128, num_classes)

        self.layers = ["fc1", "fc2", "fc3", "fc4", "fc5"]

    def forward(self, x):
        """Forward pass."""
        return self.forward_to(x, self.layers[-1])

    def forward_to(self, x, cut_layer):
        """Run through the cut layer."""
        for name in self.layers[: self.layers.index(cut_layer) + 1]:
            x = getattr(self, name)(x)
        return x

    def forward_from(self, x, cut_layer):
        """Run the layers after the cut."""
        for name in self.layers[self.layers.index(cut_layer) + 1 :]:
            x = getattr(self, name)(x)
        return x

    @staticmethod
    def get_model(*args):
        """Obtaining an instance of this model."""
        if hasattr(Config().trainer, "num_classes"):
            return Model(
                input_dim=Config().trainer.input_dim,
                num_classes=Config().trainer.num_classes,
            )
        return Model()
