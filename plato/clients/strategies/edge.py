"""
Edge client strategies.

These strategies tailor the default client pipeline for edge servers that
coordinate downstream clients before sending aggregated updates to the
central server.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

from plato.clients.strategies.base import ClientContext, TrainingStrategy
from plato.clients.strategies.defaults import DefaultLifecycleStrategy
from plato.config import Config


class EdgeLifecycleStrategy(DefaultLifecycleStrategy):
    """Lifecycle strategy that skips local data handling for edge clients."""

    def process_server_response(
        self, context: ClientContext, server_response: dict
    ) -> None:
        """Propagate global round metadata to the edge server."""
        if "current_global_round" in server_response:
            context.server.current_global_round = server_response["current_global_round"]

    def load_data(self, context: ClientContext) -> None:
        """Edge clients do not load local datasets."""

    def allocate_data(self, context: ClientContext) -> None:
        """Edge clients do not allocate local datasets."""

    def configure(self, context: ClientContext) -> None:
        """Share the edge model and prepare its upstream processors once."""
        if context.trainer is None:
            context.trainer = context.server.require_trainer()
            context.model = context.trainer.model
            context.algorithm = context.server.require_algorithm()
            self.configure_processors(context)


class EdgeTrainingStrategy(TrainingStrategy):
    """Training strategy that orchestrates aggregation on the edge server."""

    def load_payload(self, context: ClientContext, server_payload: Any) -> None:
        context.server.algorithm.load_weights(server_payload)

    async def train(self, context: ClientContext) -> tuple[Any, Any]:
        server = context.server

        training_start_time = time.perf_counter()
        await server.run_global_round()

        weights = server.algorithm.extract_weights()
        average_accuracy = server.average_accuracy
        accuracy = server.accuracy

        if (
            hasattr(Config().clients, "sleep_simulation")
            and Config().clients.sleep_simulation
        ):
            training_time = server.edge_training_time
            server.edge_training_time = 0
        else:
            training_time = time.perf_counter() - training_start_time

        comm_time = time.time()

        edge_server_comm_time = server.edge_comm_time
        server.edge_comm_time = 0

        report = SimpleNamespace(
            client_id=context.client_id,
            num_samples=server.total_samples,
            accuracy=accuracy,
            training_time=training_time,
            comm_time=comm_time,
            update_response=False,
            average_accuracy=average_accuracy,
            edge_server_comm_overhead=server.comm_overhead,
            edge_server_comm_time=edge_server_comm_time,
        )

        server.comm_overhead = 0

        return report, weights
