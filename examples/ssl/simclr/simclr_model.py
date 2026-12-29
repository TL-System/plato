"""
Model for the SimCLR algorithm.
"""

from typing import cast

from lightly.models.modules.heads import SimCLRProjectionHead
from torch import nn

from plato.config import Config
from plato.models.cnn_encoder import Model as encoder_registry


class SimCLRModel(nn.Module):
    """The model structure of SimCLR."""

    def __init__(self, encoder: nn.Module | None = None) -> None:
        super().__init__()

        self.encoder = (
            encoder
            if encoder is not None
            else encoder_registry.get(Config().trainer.encoder_name)
        )

        encoding_dim = cast(int, getattr(self.encoder, "encoding_dim"))

        self.projector = SimCLRProjectionHead(
            encoding_dim,
            Config().trainer.projection_hidden_dim,
            Config().trainer.projection_out_dim,
        )

    def forward(self, multiview_samples):
        """Forward the contrastive samples."""
        view_sample1, view_sample2 = multiview_samples
        encoded_sample1 = self.encoder(view_sample1)
        encoded_sample2 = self.encoder(view_sample2)

        projected_sample1 = self.projector(encoded_sample1)
        projected_sample2 = self.projector(encoded_sample2)
        return projected_sample1, projected_sample2
