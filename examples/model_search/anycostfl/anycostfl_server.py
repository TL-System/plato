"""
AnyCostFL algorithm trainer.
"""

from __future__ import annotations

from typing import Callable, cast

from anycostfl_algorithm import Algorithm as AnyCostAlgorithm
from torch.nn import Module

from plato.servers import fedavg
from plato.servers.model_search import client_limits
from plato.servers.strategies.aggregation import FedAvgAggregationStrategy


class AnyCostAggregationStrategy(FedAvgAggregationStrategy):
    """Aggregation strategy that defers to the AnyCostFL algorithm for merging weights."""

    async def aggregate_weights(  # pylint: disable=unused-argument
        self, updates, baseline_weights, weights_received, context
    ):
        algorithm = getattr(context, "algorithm", None)
        if algorithm is None or not hasattr(algorithm, "aggregation"):
            return None
        return algorithm.aggregation(weights_received)


class Server(fedavg.Server):
    """A federated learning server using the AnyCostFL algorithm."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
    ):
        # pylint:disable=too-many-arguments
        super().__init__(
            model,
            datasource,
            algorithm,
            trainer,
            aggregation_strategy=AnyCostAggregationStrategy(),
        )

    def customize_server_response(self, server_response: dict, client_id) -> dict:
        algorithm = cast(AnyCostAlgorithm, self.require_algorithm())
        model_factory = self.model
        if model_factory is None:
            raise RuntimeError("Server model factory is not configured.")
        server_response["rate"] = algorithm.choose_rate(
            client_limits(), cast(Callable[..., Module], model_factory)
        )
        return super().customize_server_response(server_response, client_id)

    def weights_aggregated(self, updates):
        super().weights_aggregated(updates)
        algorithm = cast(AnyCostAlgorithm, self.require_algorithm())
        algorithm.sort_channels()
