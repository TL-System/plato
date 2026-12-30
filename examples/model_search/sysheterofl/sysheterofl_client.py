"""
The client for system-heterogeneous federated learning through architecture search.

Reference: D. Yao, "Exploring System-Heterogeneous Federated Learning with Dynamic Model Selection,"
https://arxiv.org/abs/2409.08858.
"""

from plato.clients.strategies import DefaultLifecycleStrategy
from plato.config import Config


class SysHeteroFLLifecycleStrategy(DefaultLifecycleStrategy):
    """Lifecycle strategy that adapts the client model to server-provided configs."""

    # A process only has the architecture of the client that it trained last.
    answers_early = False

    _STATE_KEY = "sysheterofl"

    @staticmethod
    def _state(context):
        return context.state.setdefault(SysHeteroFLLifecycleStrategy._STATE_KEY, {})

    def process_server_response(self, context, server_response) -> None:
        super().process_server_response(context, server_response)
        state = self._state(context)
        state["config"] = server_response.get("config")
        self._apply_if_ready(context, state)

    def configure(self, context) -> None:
        super().configure(context)
        state = self._state(context)
        self._apply_if_ready(context, state)

    def _apply_if_ready(self, context, state) -> None:
        config = state.get("config")
        if config is None:
            return

        if context.trainer is not None and context.custom_model is not None:
            context.trainer.model = context.custom_model(
                configs=config,
                **Config().parameters.client_model._asdict(),
            )
