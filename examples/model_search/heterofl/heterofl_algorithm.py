"""
HeteroFL algorithm.
"""

from __future__ import annotations

import pickle
import random
import sys
from typing import Callable, cast

import numpy as np
import ptflops
import torch
from torch.nn import Module

from plato.algorithms import fedavg
from plato.config import Config


class Algorithm(fedavg.Algorithm):
    """A federated learning algorithm using the HeteroFL algorithm."""

    def __init__(self, trainer=None):
        super().__init__(trainer)
        self.current_rate: float = 1.0
        self.model_class: Callable[..., Module] | None = None
        self.size_complexities = np.zeros(5, dtype=float)
        self.flops_complexities = np.zeros(5, dtype=float)
        self.rates: np.ndarray = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])

    def _require_model(self) -> Module:
        model = self.model
        if model is None:
            raise RuntimeError("Model is not attached to the HeteroFL algorithm.")
        return cast(Module, model)

    def _require_model_class(self) -> Callable[..., Module]:
        if self.model_class is None:
            raise RuntimeError("Model class has not been set via `choose_rate`.")
        return self.model_class

    def choose_rate(
        self,
        limitation: tuple[float, float],
        model_class: Callable[..., Module],
    ) -> float:
        """
        Choose a compression rate based on current limitation.
        Update the sub model for the client.
        """
        self.model_class = model_class
        if (
            hasattr(Config().parameters, "limitation")
            and hasattr(Config().parameters.limitation, "activated")
            and Config().parameters.limitation.activated
        ):
            for index, rate_value in enumerate(self.rates):
                rate = float(rate_value)
                if self.size_complexities[index] == 0:
                    pre_model = model_class(
                        model_rate=rate, **Config().parameters.client_model._asdict()
                    )
                    payload = pre_model.state_dict()
                    size = sys.getsizeof(pickle.dumps(payload)) / 1024**2
                    self.size_complexities[index] = size
                    macs, _ = ptflops.get_model_complexity_info(
                        pre_model,
                        (3, 32, 32),
                        as_strings=False,
                        print_per_layer_stat=False,
                        verbose=False,
                    )
                    if macs is None:
                        raise RuntimeError("Unable to compute FLOPs for HeteroFL.")
                    macs_value = float(macs) / 1024**2
                    self.flops_complexities[index] = macs_value
                if index == self.rates.shape[0] - 1 or (
                    self.size_complexities[index] <= limitation[0]
                    and self.flops_complexities[index] <= limitation[1]
                ):
                    self.current_rate = rate
                    break
        else:
            rate = float(random.choice(self.rates))
            self.current_rate = rate
        return self.current_rate

    def extract_weights(self, model: Module | None = None):
        """Copy the selected submodel from the supplied snapshot or the live model."""
        if model is None:
            model = self._require_model()
        model_class = self._require_model_class()
        current_rate = self.current_rate
        pre_model = model_class(
            model_rate=current_rate, **Config().parameters.client_model._asdict()
        )
        local_parameters = pre_model.state_dict()
        for key, value in model.state_dict().items():
            if "weight" in key or "bias" in key:
                region = tuple(slice(n) for n in local_parameters[key].shape)
                local_parameters[key] = value[region].to("cpu", copy=True)
        return local_parameters

    def aggregation(self, weights_received):
        """Average each entry over contributors, keeping the rest of the model."""
        global_parameters = self._require_model().cpu().state_dict()
        for key, value in global_parameters.items():
            if "weight" not in key and "bias" not in key:
                continue
            total = torch.zeros_like(value)
            count = torch.zeros_like(value)
            for weights in weights_received:
                local = weights[key]
                region = tuple(slice(n) for n in local.shape)
                total[region] += local
                count[region] += 1
            global_parameters[key] = torch.where(
                count > 0, total / count.clamp_min(1), value
            )
        return global_parameters

    @torch.no_grad()
    def stat(self, trainloader: torch.utils.data.DataLoader) -> None:
        """Recompute batch statistics on the shared global model for this round."""
        model = self._require_model()
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.reset_running_stats()
        model.train()
        for examples, _ in trainloader:
            model(examples)
