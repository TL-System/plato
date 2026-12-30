"""
Client implementation for the MOON aggregation example.

The client composes the new trainer and provides frozen copies of the global
and historical local models required by the MOON contrastive loss.
"""

from __future__ import annotations

from plato.callbacks.server import ClientModelHistory
from plato.clients.strategies.defaults import DefaultTrainingStrategy
from plato.serialization.safetensor import deserialize_tree, serialize_tree


class MoonTrainingStrategy(DefaultTrainingStrategy):
    """Attach frozen global and historical models to the trainer context."""

    # This `train` changes neither the report nor the payload.
    answers_early = True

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
