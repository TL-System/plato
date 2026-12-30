"""
Customized Client for AntCostFL.
"""

from plato.clients.strategies import DefaultLifecycleStrategy
from plato.config import Config


class AnyCostFLLifecycleStrategy(DefaultLifecycleStrategy):
    """Lifecycle strategy that configures client models from server-provided rates."""

    # A process only has the architecture of the client that it trained last.
    answers_early = False

    _STATE_KEY = "anycostfl"

    @staticmethod
    def _state(context):
        return context.state.setdefault(AnyCostFLLifecycleStrategy._STATE_KEY, {})

    def process_server_response(self, context, server_response) -> None:
        super().process_server_response(context, server_response)
        state = self._state(context)
        state["rate"] = server_response.get("rate")
        self._apply_if_ready(context, state)

    def configure(self, context) -> None:
        super().configure(context)
        state = self._state(context)
        self._apply_if_ready(context, state)

    def _apply_if_ready(self, context, state) -> None:
        rate = state.get("rate")
        if rate is None:
            return

        if context.trainer is not None and context.custom_model is not None:
            context.trainer.model = context.custom_model(
                model_rate=rate,
                **Config().parameters.client_model._asdict(),
            )
