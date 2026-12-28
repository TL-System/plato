"""Tests for the split learning client selection strategy."""

import asyncio
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from plato.config import Config
from plato.servers.strategies.base import ServerContext
from plato.servers.strategies.client_selection import (
    SplitLearningSequentialSelectionStrategy,
)


def _build_context(seed: int = 1234) -> ServerContext:
    """Helper to construct a server context with deterministic PRNG."""
    random.seed(seed)
    context = ServerContext()
    context.server = SimpleNamespace(next_client=True)
    context.state["prng_state"] = random.getstate()
    return context


def test_split_learning_reuses_client_until_release():
    """Ensure the same client is reused while gradients are exchanged."""
    context = _build_context()
    strategy = SplitLearningSequentialSelectionStrategy()
    strategy.setup(context)

    clients_pool = [1, 2, 3]

    first_selection = strategy.select_clients(clients_pool, 1, context)
    assert len(first_selection) == 1
    server = context.server
    assert server is not None
    assert server.next_client is False

    second_selection = strategy.select_clients(clients_pool, 1, context)
    assert second_selection == first_selection
    server = context.server
    assert server is not None
    assert server.next_client is False


def test_split_learning_cycles_through_clients():
    """Ensure clients are served sequentially before re-shuffling."""
    context = _build_context()
    strategy = SplitLearningSequentialSelectionStrategy()
    strategy.setup(context)

    clients_pool = [1, 2, 3]
    selected_clients = []

    # First client
    selection = strategy.select_clients(clients_pool, 1, context)
    selected_clients.append(selection[0])

    # Release twice to collect the remaining clients.
    for _ in range(2):
        server = context.server
        assert server is not None
        server.next_client = True
        strategy.release_current_client(context)
        selection = strategy.select_clients(clients_pool, 1, context)
        selected_clients.append(selection[0])

    assert set(selected_clients) == set(clients_pool)
    assert len(selected_clients) == len(clients_pool)

    # After all clients have been used, releasing again should regenerate order.
    server = context.server
    assert server is not None
    server.next_client = True
    strategy.release_current_client(context)
    new_selection = strategy.select_clients(clients_pool, 1, context)
    assert new_selection[0] in clients_pool
    assert new_selection[0] in selected_clients


def test_split_learning_rejects_multiple_clients():
    """Ensure the strategy enforces single-client-per-round semantics."""
    context = _build_context()
    strategy = SplitLearningSequentialSelectionStrategy()
    strategy.setup(context)

    with pytest.raises(AssertionError):
        strategy.select_clients([1, 2], 2, context)


@pytest.mark.parametrize("curious", [False, True])
def test_split_server_keeps_trained_layers_tests_and_advances(
    temp_config, fake_datasource_cls, monkeypatch, curious
):
    if curious:
        directory = (
            Path(__file__).resolve().parents[2]
            / "examples/split_learning/llm_split_learning"
        )
        monkeypatch.syspath_prepend(str(directory))
        from split_learning_server_attack import CuriousServer as Server

        Config().parameters.attack = SimpleNamespace(interval=1)
    else:
        from plato.servers.split_learning import Server

    Config().clients.per_round = 1
    Config().server.do_test = False
    Config().trainer.type = Config().algorithm.type = "split_learning"

    class SplitModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.front = nn.Linear(1, 1, bias=False)
            self.back = nn.Linear(1, 1, bias=False)
            self.layers = ["front", "back"]
            self.cut_layer = "back"

    server = Server(model=SplitModel, datasource=fake_datasource_cls)
    server.configure()
    first = server.choose_clients([1, 2], 1)
    algorithm = server.require_algorithm()
    test = Mock(return_value=0.75)
    monkeypatch.setattr(server.require_trainer(), "test", test)
    if curious:
        monkeypatch.setattr(server, "attack", Mock())

    def train(features, sampler):
        assert sampler.num_samples() == 2
        algorithm.load_weights({"back.weight": torch.tensor([[8.0]])})

    monkeypatch.setattr(algorithm, "train", train)

    def receive(kind, payload):
        server.current_round += 1
        report = SimpleNamespace(
            type=kind,
            num_samples=2,
            accuracy=0,
            processing_time=0,
            training_time=0,
            comm_time=0,
        )
        server.updates = [
            SimpleNamespace(client_id=first[0], report=report, payload=payload)
        ]
        asyncio.run(server._process_reports())

    features = [(torch.ones(2, 1), torch.zeros(2))]
    receive("features", features)
    assert server.phase == "gradient"
    assert server.choose_clients([1, 2], 1) == first
    test.assert_not_called()

    receive(
        "weights",
        {"front.weight": torch.tensor([[3.0]]), "back.weight": torch.tensor([[-1.0]])},
    )
    weights = algorithm.extract_weights()
    assert weights["front.weight"].item() == 3
    assert weights["back.weight"].item() == 8
    test.assert_called_once_with(server.testset, server.testset_sampler)
    assert server.accuracy == 0.75
    assert server.customize_server_payload(None) == (None, "prompt")
    assert server.choose_clients([1, 2], 1) != first
    if curious:
        server.attack.assert_called_once_with(features)
