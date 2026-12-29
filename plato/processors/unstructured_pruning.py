"""
Implements a Processor for global unstructured pruning of model weights.
"""

import logging
from typing import Any

import torch
import torch.nn.utils.prune as prune

from plato.processors import model


class Processor(model.Processor):
    """
    Implements a Processor for global unstructured pruning of model weights.
    """

    def __init__(
        self,
        parameters_to_prune=None,
        pruning_method=prune.L1Unstructured,
        amount=0.2,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.parameters_to_prune = parameters_to_prune
        self.method = pruning_method(amount=amount)

    def process(self, data: Any) -> Any:
        """Prune only the parameters included in this payload."""
        weights = self._pruning_weights(data, self.parameters_to_prune)
        output = data.copy()
        if not weights:
            self._warn_nothing_pruned()
            return output

        flat = torch.cat([weight.flatten() for weight in weights.values()])
        sizes = [weight.numel() for weight in weights.values()]
        pruned = self.method.prune(flat).cpu().split(sizes)
        for (key, weight), part in zip(weights.items(), pruned, strict=True):
            output[key] = part.view_as(weight).to(weight.dtype)

        if self.client_id is None:
            logging.info(
                "[Server #%d] Global unstructured pruning applied.",
                self.server_id,
            )
        else:
            logging.info(
                "[Client #%d] Global unstructured pruning applied.",
                self.client_id,
            )

        return output
