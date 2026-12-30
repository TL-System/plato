"""Exchange shared weights and keep each client's personal layers locally."""

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from torch.nn import Module

from plato.algorithms import fedavg
from plato.algorithms.private_state import local_layer_keys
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
        if getattr(Config().algorithm, "local_layer_names", ()):
            local_layer_keys(self.require_model())
            # The client's assignment arrives after the broadcast is loaded.
            # Restore the selected keys when training starts, alongside any
            # other state the trainer must carry between visits.
            trainer = self._private_trainer()
            cls = type(trainer)
            name = f"{cls.__module__}.{cls.__qualname__}"
            strategy = trainer.model_update_strategy
            if strategy.private_state_name != name:
                trainer.model_update_strategy = CompositeUpdateStrategy(
                    [LocalLayersStrategy(name), strategy]
                )

    def _private_trainer(self) -> ComposableTrainer:
        trainer = self.require_trainer()
        if not isinstance(trainer, ComposableTrainer):
            raise TypeError("Private layers require a composable trainer.")
        return trainer

    def _weight_names(
        self, model: Module, state_dict: Mapping[str, torch.Tensor]
    ) -> Iterable[str]:
        names = super()._weight_names(model, state_dict)
        private = local_layer_keys(model, state_dict)
        if self.client_id == 0:
            return names
        return (name for name in names if name not in private)

    def save_local_layers(
        self,
        local_layers: Mapping[str, torch.Tensor] | None = None,
        filename: str | None = None,
    ) -> None:
        """Check the accepted version before upload, or export to a named file."""
        if filename is None:
            if local_layers is not None:
                raise ValueError("A manual layer export requires a filename.")
            store = self._private_trainer()._private_state()
            if store is None or not store.path.is_file():
                raise RuntimeError("No accepted private layers for this round.")
            return
        if local_layers is None:
            model = self.require_model()
            state = model.state_dict(keep_vars=True)
            local_layers = {
                key: self._to_transport_tensor(state[key], key)
                for key in local_layer_keys(model, state)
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
