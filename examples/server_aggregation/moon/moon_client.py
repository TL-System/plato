"""
Client implementation for the MOON aggregation example.

The client composes the new trainer and provides frozen copies of the global
and historical local models required by the MOON contrastive loss.
"""

from __future__ import annotations

from moon_model import Model as MoonModel
from moon_trainer import Trainer as MoonTrainer

from plato.callbacks.server import ClientModelHistory
from plato.clients import simple
from plato.clients.strategies.defaults import DefaultTrainingStrategy
from plato.config import Config
from plato.serialization.safetensor import deserialize_tree, serialize_tree


class MoonTrainingStrategy(DefaultTrainingStrategy):
    """Attach frozen global and historical models to the trainer context."""

    def __init__(self, buffer_size: int = 1) -> None:
        super().__init__()
        self.buffer_size = buffer_size
        self.history = ClientModelHistory()

    async def train(self, context):
        trainer = context.trainer
        path = self.history.path_for(context.client_id)
        history = deserialize_tree(path.read_bytes()) if path.is_file() else []
        historical_models = []
        for snapshot in history:
            model = trainer.clone_model()
            model.load_state_dict(snapshot)
            historical_models.append(model.to(trainer.device))

        state = trainer.context.state
        state["moon_global_model"] = trainer.clone_model().to(trainer.device)
        state["moon_prev_models"] = historical_models
        try:
            report, weights = await super().train(context)
        finally:
            state.pop("moon_global_model", None)
            state.pop("moon_prev_models", None)

        if self.buffer_size > 0:
            # Strict reload needs every name, including aliases omitted on the wire.
            history.append(trainer.model.state_dict())
            path.write_bytes(serialize_tree(history[-self.buffer_size :]))

        return report, weights


def _resolve_history_size(history_size: int | None) -> int:
    if history_size is not None:
        return history_size

    algorithm_cfg = getattr(Config(), "algorithm", None)
    return getattr(algorithm_cfg, "history_size", 1) if algorithm_cfg else 1


def create_client(
    *,
    model=None,
    datasource=None,
    algorithm=None,
    trainer=None,
    callbacks=None,
    trainer_callbacks=None,
    history_size: int | None = None,
):
    """Build a MOON client with the contrastive training strategy."""
    model = model or MoonModel
    trainer = trainer or MoonTrainer
    history_size = _resolve_history_size(history_size)

    client = simple.Client(
        model=model,
        datasource=datasource,
        algorithm=algorithm,
        trainer=trainer,
        callbacks=callbacks,
        trainer_callbacks=trainer_callbacks,
    )

    client._configure_composable(
        lifecycle_strategy=client.lifecycle_strategy,
        payload_strategy=client.payload_strategy,
        training_strategy=MoonTrainingStrategy(buffer_size=history_size),
        reporting_strategy=client.reporting_strategy,
        communication_strategy=client.communication_strategy,
    )

    return client
