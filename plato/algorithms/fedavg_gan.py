"""
The federated averaging algorithm for GAN model.
"""

from collections import OrderedDict
from typing import Any

from torch.nn import Module

from plato.algorithms import fedavg


class Algorithm(fedavg.Algorithm):
    """Federated averaging algorithm for GAN models, used by both the client and the server."""

    @property
    def generator(self) -> Module:
        return self.require_model().generator

    @property
    def discriminator(self) -> Module:
        return self.require_model().discriminator

    def compute_weight_deltas(self, baseline_weights, weights_received):
        """Extract the weights received from a client and compute the updates."""
        baseline_weights_gen, baseline_weights_disc = baseline_weights

        deltas = []
        for weight_gen, weight_disc in weights_received:
            delta_gen = OrderedDict()
            for name, current_weight in weight_gen.items():
                baseline = baseline_weights_gen[name]

                delta = self._compute_tensor_delta(current_weight, baseline, name)
                delta_gen[name] = delta

            delta_disc = OrderedDict()
            for name, current_weight in weight_disc.items():
                baseline = baseline_weights_disc[name]

                delta = self._compute_tensor_delta(current_weight, baseline, name)
                delta_disc[name] = delta

            deltas.append((delta_gen, delta_disc))

        return deltas

    def update_weights(self, deltas):
        """Update the existing model weights."""
        baseline_weights_gen, baseline_weights_disc = self.extract_weights()
        update_gen, update_disc = deltas

        updated_weights_gen = OrderedDict()
        for name, weight in baseline_weights_gen.items():
            updated_weights_gen[name] = self._apply_tensor_delta(weight, update_gen[name], name)

        updated_weights_disc = OrderedDict()
        for name, weight in baseline_weights_disc.items():
            updated_weights_disc[name] = self._apply_tensor_delta(weight, update_disc[name], name)

        return updated_weights_gen, updated_weights_disc

    def extract_weights(self, model: Any | None = None):
        """Extract weights from the model."""
        if model is None:
            model = self.require_model()
        # The base extraction owns CPU copies without moving either network.
        return (
            super().extract_weights(model.generator),
            super().extract_weights(model.discriminator),
        )

    def load_weights(self, weights):
        """Load the model weights passed in as a parameter."""
        weights_gen, weights_disc = weights
        # The client might only receive one or none of the Generator
        # and Discriminator model weight.
        if weights_gen is not None:
            self.generator.load_state_dict(weights_gen, strict=True)
        if weights_disc is not None:
            self.discriminator.load_state_dict(weights_disc, strict=True)
