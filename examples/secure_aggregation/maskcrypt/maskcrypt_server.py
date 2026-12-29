"""
A MaskCrypt server with selective homomorphic encryption support.
"""

from types import SimpleNamespace
from typing import Any, cast

from maskcrypt_algorithm import Algorithm as MaskCryptAlgorithm

from plato.servers import fedavg_he
from plato.servers.strategies.aggregation import FedAvgHEAggregationStrategy
from plato.servers.strategies.base import ServerContext


class MaskCryptAggregationStrategy(FedAvgHEAggregationStrategy):
    """Agree on a mask before averaging the corresponding encrypted models."""

    async def aggregate_weights(
        self,
        updates: list[SimpleNamespace],
        baseline_weights: dict,
        weights_received: list[Any],
        context: ServerContext,
    ) -> dict:
        if context.current_round % 2:
            server = context.server
            if server is None:
                raise RuntimeError("MaskCrypt requires a server context.")
            algorithm = cast(MaskCryptAlgorithm, server.require_algorithm())
            server.final_mask = algorithm.build_consensus_mask(weights_received)
            return baseline_weights
        return await super().aggregate_weights(
            updates, baseline_weights, weights_received, context
        )


class Server(fedavg_he.Server):
    """A MaskCrypt server with selective homomorphic encryption support."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
    ):
        selected_algorithm = algorithm or MaskCryptAlgorithm
        super().__init__(
            model,
            datasource,
            selected_algorithm,
            trainer,
            callbacks,
            aggregation_strategy=MaskCryptAggregationStrategy(),
        )
        self.last_selected_clients = []

    def configure(self) -> None:
        """Require a weight upload after every mask proposal."""
        if self._last_round() % 2:
            raise ValueError("MaskCrypt requires trainer.rounds to be even.")
        super().configure()

    def _reached_target(self, accuracy: float) -> str | None:
        if self.current_round % 2:
            return None
        return super()._reached_target(accuracy)

    def choose_clients(self, clients_pool, clients_count):
        """Choose the same clients every two rounds."""
        if self.current_round % 2 != 0 or not self.last_selected_clients:
            self.last_selected_clients = self._select_clients_with_strategy(
                clients_pool, clients_count
            )
        else:
            self.context.current_round = self.current_round
            self.client_selection_strategy.on_clients_selected(
                self.last_selected_clients, self.context
            )

        return self.last_selected_clients

    def customize_server_payload(self, payload):
        """Customize the server payload before sending to the client."""
        if self.current_round % 2 != 0:
            return self.encrypted_model
        else:
            return self.final_mask
