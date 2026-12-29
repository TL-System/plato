"""Unpack the FedEMA broadcast and mix it with the previous local model."""

import logging
from collections.abc import Mapping
from typing import Any

from utils import (
    extract_encoder,
    get_parameters_diff,
    update_parameters_moving_average,
)

from plato.config import Config
from plato.processors import base


class GlobalLocalDivergenceProcessor(base.Processor):
    """
    A processor for clients to compute the divergence between the global
    and the local model.
    """

    def __init__(self, context) -> None:
        super().__init__()
        self.context = context

    def process(self, data: Any) -> Any:
        """Pass the scale to training, where the earlier model is available."""
        if isinstance(data, Mapping):
            if "divergence_rate" not in data:
                raise KeyError("Inbound payload missing 'divergence_rate'.")
            divergence_scale_raw = data["divergence_rate"]
            weights_payload = {
                key: value for key, value in data.items() if key != "divergence_rate"
            }
        elif isinstance(data, (list, tuple)):
            mapping_items = [item for item in data if isinstance(item, Mapping)]
            if not mapping_items:
                raise TypeError(
                    "Expected mapping of model weights in server payload, "
                    f"but received types {[type(item) for item in data]}."
                )
            weights_payload = mapping_items[0]

            non_mapping_items = [item for item in data if item is not weights_payload]
            if not non_mapping_items:
                raise ValueError(
                    "Expected divergence scale accompanying model weights in payload."
                )
            divergence_scale_raw = non_mapping_items[0]
        else:
            raise TypeError(
                "Inbound payload must be a mapping or a sequence of payload components."
            )

        self.context.state["fedema_scale"] = float(divergence_scale_raw)
        return weights_payload


def mix_weights(
    client_id: int, global_layers: dict, local_layers: dict, scale: float
) -> dict:
    """Mix the two models according to the distance between their encoders."""
    encoder_layer_names = Config().algorithm.encoder_layer_names
    local = extract_encoder(local_layers, encoder_layer_names)
    received = extract_encoder(global_layers, encoder_layer_names)
    distance = get_parameters_diff(parameter_a=local, parameter_b=received)
    beta = min(float(distance * scale), 1.0)
    logging.info("[Client #%d] Mixing FedEMA models with beta %.3f.", client_id, beta)
    return update_parameters_moving_average(
        previous_parameters=local_layers, current_parameters=global_layers, beta=beta
    )
