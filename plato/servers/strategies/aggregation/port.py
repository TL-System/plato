"""
Port aggregation strategy.

Applies cosine-similarity and staleness-aware weighting for asynchronous updates.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from plato.config import Config
from plato.serialization.safetensor import deserialize_tree
from plato.servers.strategies.base import AggregationStrategy, ServerContext
from plato.utils.checkpoint_paths import checkpoint_path


class PortAggregationStrategy(AggregationStrategy):
    """Aggregate deltas using Port's similarity and staleness weighting."""

    async def aggregate_deltas(
        self,
        updates: list[SimpleNamespace],
        deltas_received: list[dict],
        context: ServerContext,
    ) -> dict:
        if not updates or not deltas_received:
            return {}

        trainer = getattr(context, "trainer", None)
        if trainer is None:
            raise RuntimeError("Port aggregation requires an attached trainer.")

        zeros_fn: Callable[[torch.Size], torch.Tensor] | None = getattr(
            trainer, "zeros", None
        )
        if zeros_fn is None or not callable(zeros_fn):
            raise RuntimeError(
                "Port aggregation requires the trainer to provide a zeros() helper."
            )

        total_samples = sum(update.report.num_samples for update in updates)

        settings = Config().server
        similarity_weight = getattr(settings, "similarity_weight", 1)
        staleness_weight = getattr(settings, "staleness_weight", 1)
        aggregation_weights: list[float] = []
        models = None

        for index, delta in enumerate(deltas_received):
            report = updates[index].report
            staleness = getattr(updates[index], "staleness", 0)
            num_samples = report.num_samples

            similarity = 1.0
            if staleness > 1 and context.current_round > 2:
                if models is None:
                    models = (
                        trainer.require_model().state_dict(),
                        self._previous_weights(context),
                    )
                similarity = self._cosine_similarity(delta, *models)
            staleness_factor = self._staleness_factor(staleness)

            logging.info("[Client %s] similarity: %s", index, (similarity + 1) / 2)
            logging.info(
                "[Client %s] staleness: %s, staleness factor: %s",
                index,
                staleness,
                staleness_factor,
            )

            sample_ratio = num_samples / total_samples if total_samples > 0 else 0.0
            raw_weight = sample_ratio * (
                (similarity + 1) / 2 * similarity_weight
                + staleness_factor * staleness_weight
            )
            logging.info("[Client %s] raw weight = %s", index, raw_weight)
            aggregation_weights.append(raw_weight)

        weight_sum = sum(aggregation_weights)
        if weight_sum == 0:
            uniform_weight = 1.0 / len(aggregation_weights)
            aggregation_weights = [uniform_weight for _ in aggregation_weights]
        else:
            aggregation_weights = [
                weight / weight_sum for weight in aggregation_weights
            ]

        logging.info(
            "[Server #%s] normalized aggregation weights: %s",
            os.getpid(),
            aggregation_weights,
        )

        avg_update = {
            name: zeros_fn(weights.shape)
            for name, weights in deltas_received[0].items()
        }

        for index, delta in enumerate(deltas_received):
            for name, value in delta.items():
                avg_update[name] += value * aggregation_weights[index]

            await asyncio.sleep(0)

        return avg_update

    @staticmethod
    def _previous_weights(context: ServerContext) -> dict:
        """The current model is from round r - 1. Compare it with round r - 2."""
        server = context.server
        if server is None:
            raise RuntimeError("Port aggregation needs the server's checkpoint.")
        previous = context.current_round - 2
        path = checkpoint_path(
            Config().params["checkpoint_path"], server._model_checkpoint(previous)
        )
        try:
            with open(path, "rb") as checkpoint:
                return deserialize_tree(checkpoint.read())
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Port cannot weight stale updates because the round {previous} "
                f"checkpoint {path} is missing."
            ) from None

    @staticmethod
    def _cosine_similarity(delta: dict, current: dict, previous: dict) -> float:
        # Updates omit private layers and repeated names of a shared tensor.
        names = [name for name in current if name in delta]

        def flatten(weights):
            return torch.cat([weights[k].detach().cpu().reshape(-1) for k in names])

        change = flatten(current) - flatten(previous)
        return float(F.cosine_similarity(change, flatten(delta), dim=0))

    @staticmethod
    def _staleness_factor(staleness: int) -> float:
        bound = getattr(Config().server, "staleness_bound", 10)
        return bound / (staleness + bound)
