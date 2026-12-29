"""Mix each client's broadcast with its own last accepted model."""

from typing import Any

import fedema_processor

from plato.callbacks.client import ClientCallback
from plato.config import Config
from plato.trainers.self_supervised_learning import SSLLocalStateStrategy
from plato.trainers.strategies.base import TrainingContext


class FedEMAState(SSLLocalStateStrategy):
    """Keep the last local network alongside the private classifier."""

    private_state_name = "fedema"

    def get_private_state(self, context: TrainingContext) -> dict[str, Any]:
        if context.model is None:
            raise ValueError("FedEMA requires a model.")
        return {
            "model": context.model.state_dict(),
            "head": super().get_private_state(context),
        }

    def load_private_state(self, state: Any, context: TrainingContext) -> None:
        super().load_private_state(None if state is None else state["head"], context)
        scale = context.state.pop("fedema_scale", None)
        if (
            state is None
            or scale is None
            or context.current_round > Config().trainer.rounds
        ):
            return
        if context.model is None:
            raise ValueError("FedEMA requires a model.")
        received = {k: v.cpu() for k, v in context.model.state_dict().items()}
        context.model.load_state_dict(
            fedema_processor.mix_weights(
                context.client_id, received, state["model"], scale
            )
        )

    def get_worker_state(self, context: TrainingContext) -> dict[str, Any]:
        # The model is already part of the normal worker result.
        return super().get_private_state(context)

    def load_worker_state(self, state: Any, context: TrainingContext) -> None:
        super().load_private_state(state, context)


class FedEMACallback(ClientCallback):
    """Unpack the divergence scale before training."""

    def on_inbound_received(self, client, inbound_processor) -> None:
        inbound_processor.processors.append(
            fedema_processor.GlobalLocalDivergenceProcessor(client.trainer.context)
        )
