"""Mask-aware aggregation for Hermes."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from plato.servers.strategies.aggregation.fedavg import FedAvgAggregationStrategy
from plato.servers.strategies.base import ServerContext


class HermesAggregationStrategy(FedAvgAggregationStrategy):
    """Share weights retained by every client and keep the rest local."""

    async def aggregate_weights(
        self,
        updates: list[SimpleNamespace],
        baseline_weights: dict,
        weights_received: list[dict],
        context: ServerContext,
    ) -> dict:
        server = context.server
        model = getattr(context.trainer, "model", None)
        if server is None or model is None:
            raise AttributeError("Hermes requires a server and a trainer with a model.")

        masks = server.masks_received
        if not masks:
            return dict(baseline_weights)

        averaged = await super().aggregate_weights(
            updates, baseline_weights, weights_received, context
        )
        if averaged is None:
            raise ValueError("Hermes requires client model weights.")

        # The mean of the personalized models is unchanged by sharing an entry
        # with every client. Compute it once, including biases and buffers.
        personalized = [dict(averaged) for _ in updates]
        layers = (
            name
            for name, layer in model.named_modules()
            if isinstance(layer, (nn.Conv2d, nn.Linear))
        )
        for step, name in enumerate(layers):
            key = f"{name}.weight" if name else "weight"
            mean = averaged[key]
            shared = torch.stack(
                [
                    torch.as_tensor(mask[step], dtype=torch.bool, device=mean.device)
                    for mask in masks
                ]
            ).all(dim=0)
            for result, local in zip(personalized, weights_received, strict=True):
                result[key] = torch.where(shared, mean, local[key])

        server.total_samples = sum(update.report.num_samples for update in updates)
        server.update_client_model(personalized, updates)
        return averaged
