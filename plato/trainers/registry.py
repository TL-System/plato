"""Select a trainer and check its training dependencies at setup."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from plato.config import Config
from plato.registry import Registry, load_module

if TYPE_CHECKING:
    from plato.trainers.base import Trainer

registered_trainers: Registry[Callable[..., Trainer]] = Registry(
    {
        "composable": "plato.trainers.composable:ComposableTrainer",
        "basic": "plato.trainers.basic:Trainer",
        "fedprox": "plato.trainers.fedprox:Trainer",
        "timm_basic": "plato.trainers.basic:TrainerWithTimmScheduler",
        "gan": "plato.trainers.gan:Trainer",
        "pfedgraph": "plato.trainers.pfedgraph:Trainer",
        "split_learning": "plato.trainers.split_learning:Trainer",
        "diff_privacy": "plato.trainers.diff_privacy:Trainer",
        "HuggingFace": "plato.trainers.huggingface:Trainer",
        "self_supervised_learning": "plato.trainers.self_supervised_learning:Trainer",
        "mlx": "plato.trainers.mlx:ComposableMLXTrainer",
    }
)


def get(model=None, callbacks=None):
    """Get the trainer with the provided name."""
    config = Config().trainer
    trainer_name = getattr(config, "type", None)
    if not trainer_name:
        raise ValueError("Trainer type must be specified in the configuration.")
    trainer = registered_trainers.get(trainer_name)
    if trainer is None:
        raise ValueError(
            f"No such trainer: {trainer_name}. "
            f"Known trainers: {', '.join(registered_trainers)}"
        )
    logging.info("Trainer: %s", trainer_name)
    if trainer_name == "self_supervised_learning" and registered_trainers.is_builtin(
        trainer_name
    ):
        load_module("lightly")
    if config.get("optimizer") == "LARS" or config.get("lr_scheduler") == "timm":
        load_module("timm")
    return trainer(model=model, callbacks=callbacks)
