"""Tests for the FedAvg GAN aggregation strategy."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from plato.servers.strategies.aggregation import FedAvgGanAggregationStrategy
from plato.servers.strategies.base import ServerContext


@pytest.mark.parametrize("network", ["both", "generator", "discriminator", "none"])
def test_gan_extracts_only_the_networks_it_sends(temp_config, network):
    from plato.algorithms.fedavg_gan import Algorithm
    from plato.servers.fedavg_gan import Server
    from plato.trainers.composable import ComposableTrainer

    temp_config.server.network_to_sync = network
    model = torch.nn.Module()
    model.generator = torch.nn.Linear(1, 2)
    model.discriminator = torch.nn.Linear(2, 1)
    server = Server()
    server.algorithm = Algorithm(ComposableTrainer(model=model))
    read = []
    for layer in model.children():
        layer.register_state_dict_pre_hook(lambda module, *_: read.append(module))
    payload = server.server_payload(1)
    expected = [
        layer for name, layer in model.named_children() if network in (name, "both")
    ]
    assert read == expected
    for layer, weights in zip(model.children(), payload, strict=True):
        if layer in expected:
            torch.testing.assert_close(weights["weight"], layer.weight)
        else:
            assert weights is None

    setattr(model, "plato_max_payload_size_mb", 1 / 1024**2)
    if network == "none":
        assert server.server_payload(1) == (None, None)
    else:
        with pytest.raises(ValueError, match="payload size"):
            server.server_payload(1)


class DummyTrainer:
    def __init__(self):
        self.device = torch.device("cpu")

    def zeros(self, shape):
        return torch.zeros(shape, device=self.device)


class DummyServer:
    def __init__(self):
        self.total_samples = 0


def _build_context():
    context = ServerContext()
    context.trainer = DummyTrainer()
    context.algorithm = SimpleNamespace()
    context.server = DummyServer()
    return context


def test_gan_aggregation_strategy_weighted_average():
    context = _build_context()
    strategy = FedAvgGanAggregationStrategy()
    strategy.setup(context)

    gen_update_a = {"w": torch.tensor([1.0, 2.0])}
    disc_update_a = {"dw": torch.tensor([3.0])}

    gen_update_b = {"w": torch.tensor([3.0, 4.0])}
    disc_update_b = {"dw": torch.tensor([9.0])}

    deltas_received = [
        (gen_update_a, disc_update_a),
        (gen_update_b, disc_update_b),
    ]

    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=2)),
        SimpleNamespace(report=SimpleNamespace(num_samples=1)),
    ]

    aggregated_gen, aggregated_disc = asyncio.run(
        strategy.aggregate_deltas(updates, deltas_received, context)
    )

    expected_gen = torch.tensor([5.0 / 3.0, 8.0 / 3.0])
    expected_disc = torch.tensor([15.0 / 3.0])

    assert torch.allclose(aggregated_gen["w"], expected_gen)
    assert torch.allclose(aggregated_disc["dw"], expected_disc)
