"""
Processor for structured pruning of model weights.
"""

import logging

import torch.nn.utils.prune as prune

from plato.processors import model


class Processor(model.Processor):
    """
    A processor for the structured pruning of model weights.
    """

    def __init__(
        self, pruning_method="ln", amount=0.2, norm=1, dim=-1, **kwargs
    ) -> None:
        super().__init__(**kwargs)

        if pruning_method == "ln":
            self.method = prune.LnStructured(amount, n=norm, dim=dim)
        elif pruning_method == "random":
            self.method = prune.RandomStructured(amount, dim=dim)
        else:
            raise ValueError(f"Unknown structured pruning method: {pruning_method}")

    def process(self, data):
        """Prune each layer in the payload independently."""
        weights = self._pruning_weights(data)
        output = data.copy()
        for key, weight in weights.items():
            output[key] = self.method.prune(weight).cpu()

        if not weights:
            self._warn_nothing_pruned()
        elif self.client_id is None:
            logging.info("[Server #%d] Structured pruning applied.", self.server_id)
        else:
            logging.info("[Client #%d] Structured pruning applied.", self.client_id)

        return output
