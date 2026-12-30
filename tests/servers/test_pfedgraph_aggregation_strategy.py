"""Tests for pFedGraph aggregation strategy."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from plato.servers.strategies.aggregation.pfedgraph import (
    PFedGraphAggregationStrategy,
    _project_to_simplex,
)
from plato.servers.strategies.base import ServerContext


class DummyServer:
    """Minimal server stub to capture client models."""

    def __init__(self, total_clients: int):
        self.total_clients = total_clients
        self.client_models: dict[int, dict[str, torch.Tensor]] = {}
        self.total_samples = 0

    def update_client_model(self, aggregated_clients_models, updates):
        for model, update in zip(aggregated_clients_models, updates):
            self.client_models[update.client_id] = model


def test_project_to_simplex_returns_probability_vector():
    vector = torch.tensor([0.2, 0.2, 0.2])
    projected = _project_to_simplex(vector)
    assert torch.all(projected >= 0)
    assert torch.isclose(projected.sum(), torch.tensor(1.0), atol=1e-6)


def test_pfedgraph_aggregation_updates_client_models():
    strategy = PFedGraphAggregationStrategy(alpha=0.5, similarity_metric="all")
    context = ServerContext()
    context.server = DummyServer(total_clients=2)

    baseline_weights = {"w": torch.tensor([0.5])}
    weights_received = [
        {"w": torch.tensor([1.0])},
        {"w": torch.tensor([2.0])},
    ]

    updates = [
        SimpleNamespace(client_id=1, report=SimpleNamespace(num_samples=1)),
        SimpleNamespace(client_id=2, report=SimpleNamespace(num_samples=1)),
    ]

    strategy.setup(context)
    global_weights = asyncio.run(
        strategy.aggregate_weights(updates, baseline_weights, weights_received, context)
    )

    assert set(context.server.client_models) == {1, 2}
    for client_weights in context.server.client_models.values():
        assert torch.isclose(client_weights["w"], torch.tensor([1.5]), atol=1e-6)

    assert global_weights is not None
    assert torch.isclose(global_weights["w"], torch.tensor([1.5]), atol=1e-6)


def test_pfedgraph_averages_integer_buffers_in_client_and_global_models():
    strategy = PFedGraphAggregationStrategy()
    context = ServerContext()
    context.server = DummyServer(total_clients=3)
    strategy.setup(context)
    updates = [
        SimpleNamespace(client_id=i, report=SimpleNamespace(num_samples=1))
        for i in (2, 1)
    ]

    def state(value):
        return {
            "weight": torch.tensor([float(value)]),
            "bn.num_batches_tracked": torch.tensor(value),
        }

    result = asyncio.run(
        strategy.aggregate_weights(updates, state(0), [state(2), state(5)], context)
    )
    assert result is not None
    for model in [result, *context.server.client_models.values()]:
        torch.testing.assert_close(model["weight"], torch.tensor([3.5]))
        torch.testing.assert_close(model["bn.num_batches_tracked"], torch.tensor(4))
    assert set(context.server.client_models) == {1, 2}


def test_pfedgraph_matches_each_row_to_its_client_in_a_sparse_round():
    strategy = PFedGraphAggregationStrategy(alpha=1.0)
    context = ServerContext()
    context.server = DummyServer(total_clients=3597)
    strategy.setup(context)
    clients = [3597, 2, 560]
    updates = [
        SimpleNamespace(client_id=i, report=SimpleNamespace(num_samples=1))
        for i in clients
    ]
    # Orthogonal updates give each client 2/3 of its own model and 1/6 of each other.
    weights = [{"w": row} for row in torch.eye(3)]
    result = asyncio.run(
        strategy.aggregate_weights(updates, {"w": torch.zeros(3)}, weights, context)
    )
    assert result is not None
    torch.testing.assert_close(result["w"], torch.full((3,), 1 / 3))
    assert set(context.server.client_models) == set(clients)
    for i, client in enumerate(clients):
        expected = torch.full((3,), 1 / 6)
        expected[i] = 2 / 3
        torch.testing.assert_close(context.server.client_models[client]["w"], expected)


def _aggregate_many(payload_dtype, baseline_dtype):
    """Aggregate 100 unequal clients; return the global and all client models."""
    generator = torch.Generator().manual_seed(7)
    weights = [
        {"w": (1 + 0.1 * torch.randn(64, generator=generator)).to(payload_dtype)}
        for _ in range(100)
    ]
    updates = [
        SimpleNamespace(client_id=i, report=SimpleNamespace(num_samples=i))
        for i in range(1, 101)
    ]
    strategy, context = PFedGraphAggregationStrategy(), ServerContext()
    context.server = DummyServer(total_clients=100)
    baseline = {"w": torch.zeros(64, dtype=baseline_dtype)}
    result = asyncio.run(
        strategy.aggregate_weights(updates, baseline, weights, context)
    )
    assert result is not None
    models = [context.server.client_models[i]["w"] for i in range(1, 101)]
    # Every pair here has similarity above 0.9, so all rows project the same shares.
    shares = torch.tensor([i / 5050 for i in range(1, 101)])
    coefficients = _project_to_simplex(shares + 1 / (2 * strategy.alpha))
    return result["w"], models, weights, shares, coefficients


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_pfedgraph_adds_half_precision_models_in_float32(dtype):
    average, models, weights, shares, row = _aggregate_many(dtype, torch.float32)
    # Clients that quantize their models do not change the dtype of the model.
    expected = sum(w["w"].float() * c for w, c in zip(weights, row, strict=True))
    assert average.dtype == torch.float32
    for model in models:
        assert model.dtype == torch.float32
        assert torch.equal(model, expected)
    assert torch.equal(average, sum(m * s for m, s in zip(models, shares, strict=True)))

    average, models, *_ = _aggregate_many(dtype, dtype)
    assert {model.dtype for model in [average, *models]} == {dtype}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pfedgraph_averages_full_precision_bit_for_bit_as_a_plain_sum(dtype):
    average, models, weights, _, row = _aggregate_many(dtype, dtype)
    assert average.dtype == dtype
    plain = sum(w["w"] * c for w, c in zip(weights, row, strict=True))
    for model in models:
        assert torch.equal(model, plain)
