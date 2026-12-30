"""
HeteroFL algorithm trainer.
"""

from __future__ import annotations

import logging
import os
from typing import Callable, cast

import torch
from heterofl_algorithm import Algorithm as HeteroAlgorithm
from torch.nn import Module

from plato.config import Config
from plato.samplers import all_inclusive
from plato.servers import fedavg
from plato.servers.model_search import client_limits
from plato.servers.strategies.aggregation import FedAvgAggregationStrategy


class HeteroFLAggregationStrategy(FedAvgAggregationStrategy):
    """Aggregation strategy that delegates to the HeteroFL algorithm."""

    async def aggregate_weights(  # pylint: disable=unused-argument
        self, updates, baseline_weights, weights_received, context
    ):
        algorithm = getattr(context, "algorithm", None)
        if algorithm is None or not hasattr(algorithm, "aggregation"):
            return None
        return algorithm.aggregation(weights_received)


class Server(fedavg.Server):
    """A federated learning server using the HeteroFL algorithm."""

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
            aggregation_strategy=HeteroFLAggregationStrategy(),
        )

    def customize_server_response(self, server_response: dict, client_id) -> dict:
        algorithm = cast(HeteroAlgorithm, self.require_algorithm())
        model_factory = self.model
        if model_factory is None:
            raise RuntimeError("Server model factory is not configured.")
        server_response["rate"] = algorithm.choose_rate(
            client_limits(), cast(Callable[..., Module], model_factory)
        )
        return super().customize_server_response(server_response, client_id)

    def weights_aggregated(self, updates) -> None:
        super().weights_aggregated(updates)
        datasource = self.require_datasource()
        algorithm = cast(HeteroAlgorithm, self.require_algorithm())
        trainset = datasource.get_train_set()
        trainset_sampler = all_inclusive.Sampler(datasource, testing=False)
        trainloader = torch.utils.data.DataLoader(
            dataset=trainset,
            batch_size=Config().trainer.batch_size,
            sampler=trainset_sampler.get(),
        )
        dataset_size = len(trainset) if hasattr(trainset, "__len__") else -1
        logging.info(
            "[Server #%d] Running sBN over %d samples.",
            os.getpid(),
            dataset_size,
        )
        # Replay the same random image transforms when resuming this round.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                trainset_sampler.random_seed + self.current_round
            )
            algorithm.stat(trainloader)
        logging.info("[Server #%d] sBN pass complete.", os.getpid())
