"""
FedBuff aggregation strategy.

Applies uniform averaging to buffered asynchronous updates.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from plato.servers.strategies.base import AggregationStrategy, ServerContext


class FedBuffAggregationStrategy(AggregationStrategy):
    """Aggregate buffered deltas using equal weights."""

    def __init__(self) -> None:
        self._baselines: dict[int, dict] = {}

    async def aggregate_weights(
        self,
        updates: list[SimpleNamespace],
        baseline_weights: dict,
        weights_received: list[dict],
        context: ServerContext,
    ) -> dict:
        """Apply each client's change from its dispatch model to the current model."""
        server = context.server
        if server is None:
            raise RuntimeError("FedBuff requires an attached server.")
        algorithm = server.require_algorithm()

        # The global model stays fixed from selection until this buffer flush.
        self._baselines[context.current_round] = baseline_weights
        deltas = []
        for update, weights in zip(updates, weights_received, strict=True):
            started = context.current_round - update.staleness
            sent = self._baselines[started]
            deltas.extend(algorithm.compute_weight_deltas(sent, [weights]))

        # Older rounds matter only while a client is training or queued in simulation.
        keep = {context.current_round}
        keep.update(c["starting_round"] for c in server.training_clients.values())
        keep.update(c["starting_round"] for _, _, c in server.reported_clients)
        self._baselines = {r: self._baselines[r] for r in keep}

        average = await self.aggregate_deltas(updates, deltas, context)
        return algorithm.update_weights(average)

    async def aggregate_deltas(
        self,
        updates: list[SimpleNamespace],
        deltas_received: list[dict],
        context: ServerContext,
    ) -> dict:
        if not deltas_received:
            return {}

        weight = 1.0 / len(deltas_received)

        trainer = getattr(context, "trainer", None)
        zeros_fn: Callable[[Any], Any] | None = (
            cast(Callable[[Any], Any], trainer.zeros)
            if trainer is not None and hasattr(trainer, "zeros")
            else None
        )

        avg_update = {
            name: zeros_fn(delta.shape)
            if zeros_fn is not None
            else np.zeros_like(delta)
            for name, delta in deltas_received[0].items()
        }

        for delta in deltas_received:
            for name, value in delta.items():
                avg_update[name] += value * weight

            await asyncio.sleep(0)

        return avg_update
