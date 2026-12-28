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
        self.pruning_method = pruning_method
        self.amount = amount
        self.model = None

    def process(self, data: Any) -> Any:
        """Prune only the parameters included in this payload."""
        trainer = getattr(self, "trainer", None)
        if trainer is None or getattr(trainer, "model", None) is None:
            raise RuntimeError(
                "UnstructuredPruning processor requires an attached trainer with a model."
            )

        self.model = trainer.model

        names = {module: name for name, module in self.model.named_modules()}
        candidates = self.parameters_to_prune
        if candidates is None:
            candidates = [
                (module, "weight")
                for module in names
                if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear))
            ]
        selected = {}
        for module, name in candidates:
            prefix = names[module]
            key = f"{prefix}.{name}" if prefix else name
            if key in data:
                selected[key] = (module, name)
        output = data.copy()
        if not selected:
            return output

        prune.global_unstructured(
            list(selected.values()),
            pruning_method=self.pruning_method,
            amount=self.amount,
        )

        for key, (module, name) in selected.items():
            prune.remove(module, name)
            output[key] = getattr(module, name).detach().cpu()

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

    def _process_layer(self, layer: torch.Tensor) -> torch.Tensor:
        return layer
