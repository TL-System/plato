"""A small late-fusion network: one sub-network for each modality, then a fusion."""

import torch
from hgb_datasource import ACTIVITIES, MODALITIES
from torch import nn

from plato.config import Config

FUSION = "fusion"
LOSSES = [*MODALITIES, FUSION]


def classifier(features: int) -> nn.Sequential:
    """Two fully connected layers, for a modality or for the fusion."""
    return nn.Sequential(
        nn.Linear(features, 64), nn.ReLU(), nn.Linear(64, len(ACTIVITIES))
    )


class Model(nn.Module):
    """Predict from the joined features of all modalities."""

    def __init__(self):
        super().__init__()
        # The server tests with all modalities, unless the run has only one. A client
        # that lacks a modality removes it here.
        setting = getattr(Config().data, "modalities_per_client", "all")
        self.modalities = [setting] if setting in MODALITIES else list(MODALITIES)
        self.encoders = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Conv1d(3, 32, 5, padding=2),
                    nn.ReLU(),
                    nn.MaxPool1d(4),
                    nn.Conv1d(32, 64, 5, padding=2),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                )
                for name in MODALITIES
            }
        )
        self.heads = nn.ModuleDict({name: classifier(64) for name in MODALITIES})
        self.fusion = classifier(64 * len(MODALITIES))

    def predictions(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the outputs of each available modality and of the fusion."""
        features, outputs = [], {}
        for index, name in enumerate(MODALITIES):
            if name in self.modalities:
                features.append(self.encoders[name](inputs[:, index]))
                outputs[name] = self.heads[name](features[-1])
            else:
                features.append(inputs.new_zeros(len(inputs), 64))
        outputs[FUSION] = self.fusion(torch.cat(features, dim=1))
        return outputs

    def forward(self, inputs: torch.Tensor):
        """Training needs every output, a test only the prediction of the fusion."""
        outputs = self.predictions(inputs)
        return outputs if self.training else outputs[FUSION]
