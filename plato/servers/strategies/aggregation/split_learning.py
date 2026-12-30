"""Server-side training and model assembly for split learning."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

from plato.datasources import feature
from plato.samplers import all_inclusive
from plato.servers.strategies.aggregation.fedavg import FedAvgAggregationStrategy
from plato.servers.strategies.base import ServerContext


class SplitLearningAggregationStrategy(FedAvgAggregationStrategy):
    """Train on intermediate features or merge the client's front layers."""

    async def aggregate_weights(
        self,
        updates: list[SimpleNamespace],
        baseline_weights: dict,
        weights_received: list[Any],
        context: ServerContext,
    ) -> dict:
        server = context.server
        if server is None:
            raise RuntimeError("Split learning requires a server context.")
        algorithm = server.require_algorithm()
        payload = weights_received[0]
        kind = updates[0].report.type
        if kind == "features":
            logging.info("[%s] Features received, computing gradients.", server)
            if server.phase == "prompt":
                server.require_trainer().start_turn(
                    server.current_round, updates[0].report.num_samples
                )
            dataset = feature.DataSource([payload])
            algorithm.train(dataset, all_inclusive.Sampler(dataset))
            server.phase = "gradient"
        elif kind == "weights" and server.phase == "gradient":
            # Only the server has trained the layers after the cut.
            algorithm.update_weights_before_cut(payload)
            # A process that tests the model cannot receive its state from a GPU.
            server.require_trainer().optimizer = None
            server.phase = "prompt"
        else:
            raise ValueError(
                f"Unexpected split learning reply {kind!r} in {server.phase}."
            )

        return algorithm.extract_weights()
