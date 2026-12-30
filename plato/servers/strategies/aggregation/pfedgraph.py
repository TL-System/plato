"""
pFedGraph aggregation strategy.

Implements collaboration-graph-based aggregation with simplex projection.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Sequence

import torch

from plato.servers.strategies.aggregation.fedavg import FedAvgAggregationStrategy
from plato.servers.strategies.base import AggregationStrategy, ServerContext


def _project_to_simplex(vector: torch.Tensor) -> torch.Tensor:
    """
    Project a vector onto the probability simplex.

    Returns the closest non-negative vector that sums to 1. Uses the algorithm
    from: Wang & Carreira-Perpinan (2013).
    """
    if vector.numel() == 1:
        return torch.ones_like(vector)

    sorted_vec, _ = torch.sort(vector, descending=True)
    cumulative = torch.cumsum(sorted_vec, dim=0) - 1.0
    indices = torch.arange(
        1, vector.numel() + 1, device=vector.device, dtype=vector.dtype
    )
    condition = sorted_vec - cumulative / indices > 0
    if not torch.any(condition):
        theta = cumulative[-1] / vector.numel()
    else:
        rho = int(torch.nonzero(condition, as_tuple=False)[-1].item())
        theta = cumulative[rho] / (rho + 1)
    return torch.clamp(vector - theta, min=0.0)


def _flatten_weight_diff(
    weights: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
    layer_filters: Sequence[str] | None,
) -> torch.Tensor:
    """Flatten weight differences for selected layers."""
    parts = []
    for name, tensor in weights.items():
        if layer_filters and not any(
            filter_key in name for filter_key in layer_filters
        ):
            continue
        parts.append((tensor - reference[name]).reshape(-1))
    if not parts:
        for name, tensor in weights.items():
            parts.append((tensor - reference[name]).reshape(-1))
    return torch.cat(parts)


class PFedGraphAggregationStrategy(AggregationStrategy):
    """Average the selected models with each client's projected coefficients."""

    def __init__(
        self,
        *,
        alpha: float = 0.8,
        similarity_metric: str = "all",
        similarity_layers: Sequence[str] | None = None,
        eps: float = 1e-12,
    ):
        if alpha <= 0:
            raise ValueError("alpha must be positive for pFedGraph.")

        self.alpha = alpha
        self.similarity_metric = similarity_metric
        self.similarity_layers = list(similarity_layers) if similarity_layers else None
        self.eps = eps
        self.initial_weights: dict[str, torch.Tensor] | None = None

    def setup(self, context: ServerContext) -> None:
        algorithm = getattr(context, "algorithm", None)
        if algorithm is not None and hasattr(algorithm, "extract_weights"):
            baseline = algorithm.extract_weights()
            self.initial_weights = {
                name: tensor.detach().cpu().clone() for name, tensor in baseline.items()
            }

    async def aggregate_weights(
        self,
        updates: list[SimpleNamespace],
        baseline_weights: dict,
        weights_received: list[dict],
        context: ServerContext,
    ) -> dict | None:
        if not updates or not weights_received:
            return dict(baseline_weights)

        server = getattr(context, "server", None)
        if server is None:
            raise AttributeError("pFedGraph aggregation requires server context.")
        if not hasattr(server, "update_client_model"):
            raise AttributeError(
                "pFedGraph aggregation requires server.update_client_model."
            )

        if self.initial_weights is None:
            self.initial_weights = {
                name: tensor.detach().cpu().clone()
                for name, tensor in baseline_weights.items()
            }

        total_samples = sum(update.report.num_samples for update in updates)
        if total_samples <= 0:
            sample_weights = torch.full(
                (len(updates),),
                1.0 / len(updates),
                dtype=torch.float32,
            )
        else:
            sample_weights = torch.tensor(
                [update.report.num_samples / total_samples for update in updates],
                dtype=torch.float32,
            )

        weights_cpu = [
            {name: tensor.detach().cpu() for name, tensor in weights.items()}
            for weights in weights_received
        ]

        aggregated_weights = []
        for row in self._compute_difference_matrix(weights_cpu):
            coefficients = _project_to_simplex(sample_weights - row / (2 * self.alpha))
            aggregated_weights.append(
                self._weighted_average(weights_cpu, coefficients, baseline_weights)
            )
        server.update_client_model(aggregated_weights, updates)

        server.total_samples = total_samples

        return self._weighted_average(
            aggregated_weights, sample_weights, baseline_weights
        )

    def _resolve_similarity_layers(self) -> Sequence[str] | None:
        if self.similarity_layers:
            return self.similarity_layers
        if self.similarity_metric == "fc":
            return ["fc"]
        return None

    def _compute_difference_matrix(
        self, weights_cpu: list[dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        initial_weights = self.initial_weights
        if initial_weights is None:
            raise RuntimeError("pFedGraph initial weights have not been initialised.")

        layer_filters = self._resolve_similarity_layers()
        flat_diffs = [
            _flatten_weight_diff(weights, initial_weights, layer_filters)
            for weights in weights_cpu
        ]
        num_clients = len(flat_diffs)
        diff_matrix = torch.zeros((num_clients, num_clients), dtype=torch.float32)

        for i in range(num_clients):
            for j in range(i, num_clients):
                vec_i = flat_diffs[i]
                vec_j = flat_diffs[j]
                denom = (vec_i.norm() * vec_j.norm()).clamp_min(self.eps)
                cos_sim = torch.dot(vec_i, vec_j) / denom
                diff = -cos_sim
                if diff < -0.9:
                    diff = torch.tensor(-1.0)
                diff_matrix[i, j] = diff
                diff_matrix[j, i] = diff

        return diff_matrix

    @staticmethod
    def _weighted_average(
        models: list[dict[str, torch.Tensor]],
        coefficients: torch.Tensor,
        reference: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Average in at least 32 bits, then match the dtypes of the reference."""
        result = {}
        for name, tensor in reference.items():
            # Half precision would round away the small shares of many clients.
            average = sum(
                model[name].to(torch.promote_types(model[name].dtype, torch.float32))
                * weight
                for model, weight in zip(models, coefficients, strict=True)
            )
            result[name] = FedAvgAggregationStrategy._cast_tensor_like(
                average.to(tensor.device), tensor
            )
        return result


__all__ = ["PFedGraphAggregationStrategy"]
