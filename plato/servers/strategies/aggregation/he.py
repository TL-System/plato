"""Aggregation strategy for homomorphic-encrypted FedAvg."""

from __future__ import annotations

from plato.servers.strategies.base import AggregationStrategy, ServerContext


class FedAvgHEAggregationStrategy(AggregationStrategy):
    """Aggregate updates that mix encrypted and unencrypted weights."""

    async def aggregate_deltas(
        self,
        updates,
        deltas_received,
        context: ServerContext,
    ):
        raise NotImplementedError(
            "FedAvgHEAggregationStrategy operates on weights directly."
        )

    async def aggregate_weights(
        self,
        updates,
        baseline_weights,
        weights_received,
        context: ServerContext,
    ) -> dict:
        server = context.server
        if server is None:
            raise RuntimeError("HE aggregation requires a server context.")
        server.encrypted_model = server._fedavg_hybrid(updates, weights_received)
        # The next round uses the serialized aggregate. Only clients decrypt it.
        return baseline_weights
