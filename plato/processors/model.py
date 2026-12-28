"""
Base processor for processing PyTorch models.
"""

import logging
import pickle
import sys
from collections import OrderedDict
from collections.abc import Mapping, MutableMapping
from typing import Any

import torch

from plato.processors import base


class Processor(base.Processor):
    """Base processor for processing PyTorch models."""

    def __init__(self, client_id=None, server_id=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.client_id = client_id
        self.server_id = server_id

    def process(
        self, data: MutableMapping[str, torch.Tensor]
    ) -> MutableMapping[str, torch.Tensor]:
        """
        Processes PyTorch model parameter.
        The data is a state_dict of a PyTorch model.
        """
        old_data_size = sys.getsizeof(pickle.dumps(data))

        new_data: MutableMapping[str, torch.Tensor] = OrderedDict()
        for layer_name, layer_params in data.items():
            new_data[layer_name] = self._process_layer(layer_params)

        new_data_size = sys.getsizeof(pickle.dumps(new_data))

        if self.client_id is None:
            logging.info(
                "[Server #%d] Processed the model and changed its size from %.2f MB to %.2f MB.",
                self.server_id,
                old_data_size / 1024**2,
                new_data_size / 1024**2,
            )
        else:
            logging.info(
                "[Client #%d] Processed the model and changed its size from %.2f MB to %.2f MB.",
                self.client_id,
                old_data_size / 1024**2,
                new_data_size / 1024**2,
            )

        return new_data

    @staticmethod
    def _payload_names(
        model: torch.nn.Module, data: Mapping[str, Any]
    ) -> dict[torch.Tensor, str]:
        """Map each model tensor to its name in the payload.

        A tensor that several layers share travels under only one of their names.
        """
        state = model.state_dict(keep_vars=True)
        return {state[name]: name for name in data if name in state}

    def _warn_nothing_pruned(self) -> None:
        """Tell the user that no layer of the payload can be pruned."""
        logging.warning(
            "[%s] Pruning changed nothing: the payload has no weights of "
            "Conv2d or Linear layers.",
            f"Server #{self.server_id}"
            if self.client_id is None
            else f"Client #{self.client_id}",
        )

    def _process_layer(self, layer: torch.Tensor) -> torch.Tensor:
        """Processes an individual layer of the model."""
        return layer
