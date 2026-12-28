"""
DiLoCo aggregation strategy.

The clients' average change is a pseudo-gradient for an outer optimizer on the
server, which follows the update rule of `torch.optim.SGD`.

Reference: A. Douillard et al., "DiLoCo: Distributed Low-Communication Training
of Language Models," https://arxiv.org/abs/2311.08105.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from plato.servers.strategies.aggregation.fedavg import FedAvgAggregationStrategy
from plato.servers.strategies.base import ServerContext


def _choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(
            f"server.diloco.{name} must be one of {', '.join(choices)}; got {value!r}."
        )
    return value


class DiLoCoAggregationStrategy(FedAvgAggregationStrategy):
    """Average client deltas, then take one step with the outer optimizer."""

    def __init__(
        self,
        outer_optimizer: str = "nesterov",
        outer_learning_rate: float = 0.7,
        outer_momentum: float = 0.9,
        aggregation_weighting: str = "uniform",
        apply_outer_optimizer_to: str = "parameters",
    ):
        super().__init__()
        self.outer_optimizer = _choice(
            "outer_optimizer", outer_optimizer, ("sgd", "sgdm", "nesterov")
        )
        self.aggregation_weighting = _choice(
            "aggregation_weighting", aggregation_weighting, ("uniform", "num_samples")
        )
        self.apply_outer_optimizer_to = _choice(
            "apply_outer_optimizer_to",
            apply_outer_optimizer_to,
            ("parameters", "all_floating"),
        )
        if not outer_learning_rate > 0:
            raise ValueError("server.diloco.outer_learning_rate must be positive.")
        if not 0 <= outer_momentum < 1:
            raise ValueError("server.diloco.outer_momentum must be in [0, 1).")
        self.outer_learning_rate = outer_learning_rate
        self.outer_momentum = outer_momentum
        self.momentum: dict[str, torch.Tensor] = {}

    async def aggregate_deltas(
        self,
        updates: list[SimpleNamespace],
        deltas_received: list[dict],
        context: ServerContext,
    ) -> dict:
        """Return the outer optimizer's change to the global model."""
        if self.aggregation_weighting == "uniform":
            updates = [
                SimpleNamespace(
                    report=SimpleNamespace(
                        num_samples=1, type=getattr(update.report, "type", "weights")
                    )
                )
                for update in updates
            ]
        average = await super().aggregate_deltas(updates, deltas_received, context)
        averaged_only = self._averaged_only(context)
        return {
            name: self._outer_step(name, delta)
            if delta.is_floating_point() and name not in averaged_only
            else delta
            for name, delta in average.items()
        }

    def _outer_step(self, name: str, delta: torch.Tensor) -> torch.Tensor:
        """Apply the SGD rule. The outer gradient is the negative delta."""
        if self.outer_optimizer != "sgd":
            momentum = delta
            if name in self.momentum:
                momentum = self.outer_momentum * self.momentum[name] + delta
            self.momentum[name] = momentum
            if self.outer_optimizer == "nesterov":
                delta = delta + self.outer_momentum * momentum
            else:
                delta = momentum
        return self.outer_learning_rate * delta

    def _averaged_only(self, context: ServerContext) -> set[str]:
        """Name the buffers and frozen parameters, which take the plain average.

        Adapter payloads rename parameters but contain neither, so excluding
        these names is safe where matching the trainable names would fail.
        """
        if self.apply_outer_optimizer_to == "all_floating":
            return set()
        if context.trainer is None:
            raise RuntimeError("DiLoCo needs the server's model to find its buffers.")
        model = context.trainer.require_model()
        names = {name for name, _ in model.named_buffers(remove_duplicate=False)}
        return names | {
            name
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if not parameter.requires_grad
        }
