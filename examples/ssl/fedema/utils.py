"""
Tools used by the FedEMA algorithm.
"""

from collections.abc import Mapping

import torch

from plato.config import Config


def encoder_distance(
    global_model: torch.nn.Module, local_layers: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Measure one L2 distance over encoder parameters, excluding buffers."""
    layers = set(Config().algorithm.encoder_layer_names)
    squared_distance = torch.zeros(())
    for name, parameter in global_model.named_parameters():
        if layers.intersection(name.split(".")):
            diff = parameter.detach().cpu() - local_layers[name]
            squared_distance += diff.square().sum()
    return squared_distance.sqrt()


def update_parameters_moving_average(
    previous_parameters: dict, current_parameters: dict, beta=0.999
):
    """
    Perform the moving average to update the model.

    The weights is directly a OrderDict containing the
    parameters that will be assigned to the model by using moving
    average.

    The hyper-parameters ξ ← βξ + (1 − β)θ

        The most important parameter beta in the moving average
          update method.
        beta:
          - 1: maintain the previous model without being updated with the
              latest weights
          - 0: replace the previous model with the latest weights directly.

    With the increase of the beta, the importance of previous model will increase.
    """

    for parameter_name in previous_parameters:
        if previous_parameters[parameter_name] is not None:
            current_parameters[parameter_name] = (
                previous_parameters[parameter_name] * beta
                + (1 - beta) * current_parameters[parameter_name]
            )

    return current_parameters
