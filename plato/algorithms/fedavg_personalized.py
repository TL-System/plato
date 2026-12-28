"""Exchange shared weights and keep each client's personal layers locally."""

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from torch.nn import Module

from plato.algorithms import fedavg
from plato.algorithms.private_state import private_state_path
from plato.config import Config
from plato.serialization.safetensor import deserialize_tree, serialize_tree
from plato.trainers.base import Trainer
from plato.utils.checkpoint_paths import checkpoint_path


class Algorithm(fedavg.Algorithm):
    """Personalized FedAvg with a full server template and shared-only uploads."""

    def __init__(self, trainer: Trainer | None):
        super().__init__(trainer)
        self._local_keys: set[str] = set()
        layers = set(getattr(Config().algorithm, "local_layer_names", ()))
        if layers:
            model = self.require_model()
            components = {
                part for name, _ in model.named_parameters() for part in name.split(".")
            }
            unknown = layers - components
            if unknown:
                raise ValueError(
                    "local_layer_names matched no parameter: "
                    + ", ".join(sorted(unknown))
                )
            # A tensor shared with a public layer is private under every name.
            state = model.state_dict(keep_vars=True)
            private = {
                id(state[key]) for key in state if layers.intersection(key.split("."))
            }
            self._local_keys = {key for key in state if id(state[key]) in private}

    def _local_path(self) -> Path:
        trainer = type(self.require_trainer())
        return Path(
            private_state_path(
                f"{trainer.__module__}.{trainer.__qualname__}",
                self.client_id,
                "local_layers",
                suffix=".safetensors",
            )
        )

    def _weight_names(
        self, model: Module, state_dict: Mapping[str, torch.Tensor]
    ) -> Iterable[str]:
        names = super()._weight_names(model, state_dict)
        if self.client_id == 0:
            return names
        return (name for name in names if name not in self._local_keys)

    def load_weights(self, weights):
        """Restore local state over the server template when the client returns."""
        if self.client_id and self._local_keys:
            path = self._local_path()
            if path.is_file():
                local = deserialize_tree(path.read_bytes())
                weights = {
                    **weights,
                    **{k: v for k, v in local.items() if k in self._local_keys},
                }
        super().load_weights(weights)

    def save_local_layers(
        self,
        local_layers: Mapping[str, torch.Tensor] | None = None,
        filename: str | None = None,
    ) -> None:
        """Persist local tensors separately from the outbound payload."""
        if local_layers is None:
            state = self.require_model().state_dict()
            local_layers = {
                key: self._to_transport_tensor(state[key], key)
                for key in self._local_keys
            }
        if filename is None:
            path = self._local_path()
        else:
            root = Config().params["model_path"]
            relative = (
                os.path.relpath(filename, root) if os.path.isabs(filename) else filename
            )
            path = Path(checkpoint_path(root, relative))
            if path.suffix != ".safetensors":
                raise ValueError(
                    "Personalized layer checkpoints must end with '.safetensors'."
                )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(serialize_tree(local_layers))
