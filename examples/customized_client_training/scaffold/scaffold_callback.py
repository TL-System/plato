"""
Customize the list of inbound and outbound processors for scaffold clients through callbacks.
"""

from typing import Any, List, Optional

from plato.callbacks.client import ClientCallback
from plato.processors import base
from plato.trainers.strategies.algorithms.scaffold_strategy import (
    validate_control_variates,
)


class ExtractControlVariatesProcessor(base.Processor):
    """
    A processor for clients to extract the control variates that are attached to the payload
    by the server.
    """

    def __init__(self, client_id, trainer, **kwargs) -> None:
        super().__init__(**kwargs)

        self.client_id = client_id
        self.trainer: Optional[Any] = trainer

    def process(self, data: Any) -> Any:
        trainer = self.trainer
        if trainer is None:
            raise ValueError("SCAFFOLD inbound processor requires the active trainer.")
        trainer.context.state.pop("server_control_variate", None)
        trainer.context.state.pop("client_control_variate_delta", None)
        if not isinstance(data, (list, tuple)) or len(data) != 2:
            raise ValueError(
                "SCAFFOLD requires a current [weights, server_controls] payload."
            )
        controls = validate_control_variates(trainer.model, data[1])
        trainer.context.state["server_control_variate"] = controls
        return data[0]


class SendControlVariateProcessor(base.Processor):
    """
    A processor for clients to attach additional items to the client payload.
    Sends Δc_i (client control variate delta) as required by SCAFFOLD Eq. (5).
    """

    def __init__(self, client_id, trainer, **kwargs) -> None:
        super().__init__(**kwargs)

        self.client_id = client_id
        self.trainer = trainer

    def process(self, data: Any) -> List[Any]:
        trainer = self.trainer
        if trainer is None:
            raise ValueError("SCAFFOLD outbound processor requires the active trainer.")
        delta = trainer.model_update_strategy.get_update_payload(trainer.context)[
            "control_variate_delta"
        ]
        return [data, validate_control_variates(trainer.model, delta)]


class ScaffoldCallback(ClientCallback):
    """Unpack the server controls and attach this client's control change."""

    # The change of the control variates is known at the end of the training.
    answers_early = False

    def on_inbound_received(self, client, inbound_processor) -> None:
        inbound_processor.set_at_codec(
            ExtractControlVariatesProcessor(client.client_id, client.trainer)
        )

    def on_outbound_ready(self, client, report, outbound_processor) -> None:
        outbound_processor.set_at_codec(
            SendControlVariateProcessor(client.client_id, client.trainer)
        )
