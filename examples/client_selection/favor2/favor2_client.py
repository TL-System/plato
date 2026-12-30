"""The first contact uses the regular trainer but reports no training statistics."""

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor, nn

from plato.clients.strategies import ClientContext, DefaultTrainingStrategy
from plato.config import Config


def check_privacy(trainer: object = None) -> None:
    """Check the request and the trainer actually built on either side."""
    config = Config()
    if (
        getattr(trainer, "is_private", False)
        or config.algorithm.get("defense") == "DP"
        or any(
            section.get("type") == "diff_privacy"
            or section.get("differential_privacy")
            or any(key.startswith("dp_") for key in section)
            for section in (config.trainer, config.clients, config.server)
        )
    ):
        raise ValueError(
            "Favor 2 cannot use private training. Its first contact reveals "
            "last-layer changes outside the privacy budget."
        )


def linear_layer(model: nn.Module, name: str | None = None) -> nn.Linear:
    """Find the named linear layer or the last one in module order."""
    layers = [
        layer
        for key, layer in model.named_modules()
        if isinstance(layer, nn.Linear) and (name is None or name == key)
    ]
    if not layers:
        detail = "" if name is None else f" named {name!r}"
        raise ValueError(f"Favor 2 needs a linear layer{detail} in the model.")
    return layers[-1]


@torch.no_grad()
def snapshot(layer: nn.Linear) -> Tensor:
    """Copy the rows of the weight matrix followed by the bias, if present."""
    return nn.utils.parameters_to_vector(layer.parameters()).cpu()


class ContactTraining(DefaultTrainingStrategy):
    """Use round zero for the contact. All later assignments train normally."""

    async def train(self, context: ClientContext) -> tuple[Any, Any]:
        trainer = context.trainer
        check_privacy(trainer)
        if context.current_round != 0:
            return await super().train(context)

        config = Config()
        settings = config.server.get("favor2", {})
        layer = linear_layer(trainer.model, settings.get("layer"))
        start = snapshot(layer)
        # Keep the contact's step limit and momentum local to this call.
        options = config.trainer._asdict()
        options["local_steps_per_round"] = settings.get("contact_batches", 10)
        options["preserve_optimizer_state"] = False
        begin = time.perf_counter()
        await asyncio.to_thread(
            trainer.train_model,
            options,
            context.trainset,
            trainer.partition(context.sampler),
        )
        report = SimpleNamespace(
            client_id=context.client_id, training_time=time.perf_counter() - begin
        )
        return report, snapshot(layer) - start
