"""Exchange shared weights and keep each client's personal layers locally."""

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from torch.nn import Module

from plato.algorithms import fedavg
from plato.config import Config
from plato.serialization.safetensor import serialize_tree
from plato.trainers.base import Trainer
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.model_update import (
    CompositeUpdateStrategy,
    LocalLayersStrategy,
)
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
            # The client's assignment arrives after the broadcast is loaded.
            # Restore the selected keys when training starts, alongside any
            # other state the trainer must carry between visits.
            if not isinstance(trainer, ComposableTrainer):
                raise TypeError("Private layers require a composable trainer.")
            cls = type(trainer)
            name = f"{cls.__module__}.{cls.__qualname__}"
            strategy = trainer.model_update_strategy
            if strategy.private_state_name != name:
                trainer.model_update_strategy = CompositeUpdateStrategy(
                    [LocalLayersStrategy(name, self._local_keys), strategy]
                )

    def _weight_names(
        self, model: Module, state_dict: Mapping[str, torch.Tensor]
    ) -> Iterable[str]:
        names = super()._weight_names(model, state_dict)
        if self.client_id == 0:
            return names
        return (name for name in names if name not in self._local_keys)

    def save_local_layers(
        self,
        local_layers: Mapping[str, torch.Tensor] | None = None,
        filename: str | None = None,
    ) -> None:
        """Check the accepted version before upload, or export to a named file."""
        if filename is None:
            if local_layers is not None:
                raise ValueError("A manual layer export requires a filename.")
            store = self.require_trainer()._private_state()
            if store is None or not store.path.is_file():
                raise RuntimeError("No accepted private layers for this round.")
            return
        if local_layers is None:
            state = self.require_model().state_dict()
            local_layers = {
                key: self._to_transport_tensor(state[key], key)
                for key in self._local_keys
            }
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
