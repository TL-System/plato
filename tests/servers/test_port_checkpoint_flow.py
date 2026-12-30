"""Port uses the ordinary round checkpoint only for stale updates."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from plato.config import Config
from plato.servers.strategies.aggregation import port


@pytest.fixture
def server(temp_config, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("examples/async/port").resolve()))
    import port_server

    temp_config.server.do_test = False
    temp_config.trainer.rounds = 5
    instance = port_server.Server(model=lambda: torch.nn.Linear(2, 1))
    instance.configure()
    return instance


def _aggregate(server, round_number, *rows):
    server.context.current_round = round_number
    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=n), staleness=stale)
        for n, stale, _ in rows
    ]
    deltas = [{"weight": torch.tensor([values])} for _, _, values in rows]
    return asyncio.run(
        server.aggregation_strategy.aggregate_deltas(updates, deltas, server.context)
    )["weight"]


def test_actual_port_hook_to_stale_similarity_and_aggregation(server):
    model = server.require_trainer().require_model()
    with torch.no_grad():
        model.weight.fill_(1)
        model.bias.zero_()
    server.current_round = 1
    server.weights_aggregated([])
    server.save_to_checkpoint()
    params = Config().params
    assert not list(Path(params["model_path"]).glob("model_1.*"))
    assert Path(params["checkpoint_path"], server._model_checkpoint(1)).is_file()

    with torch.no_grad():
        model.weight.copy_(torch.tensor([[3.0, 2.0]]))
        model.bias.fill_(100)
    model.train()
    stale = (1, 2, [2.0, -1.0])
    fresh = (6, 0, [-1.0, 4.0])
    with patch.object(port, "deserialize_tree", wraps=port.deserialize_tree) as read:
        result = _aggregate(server, 3, stale, fresh, stale)
        read.assert_called_once()

    # A private bias is absent from the updates. Compare only [2, 1] and [2, -1].
    stale_weight = 0.25 * ((3 / 5 + 1) / 2 + 10 / 12)
    fresh_weight = 0.75 * 2
    ratio = stale_weight / (stale_weight + fresh_weight)
    expected = torch.tensor([[2 * ratio - (1 - ratio), -ratio + 4 * (1 - ratio)]])
    torch.testing.assert_close(result, expected)
    assert torch.equal(model.weight, torch.tensor([[3.0, 2.0]]))
    assert model.training


@pytest.mark.parametrize("round_number,staleness", [(1, 2), (2, 2), (3, 1), (4, 0)])
def test_port_skips_the_checkpoint_without_a_direction_to_compare(
    server, round_number, staleness
):
    result = _aggregate(server, round_number, (1, staleness, [2.0, -1.0]))
    torch.testing.assert_close(result, torch.tensor([[2.0, -1.0]]))


def test_port_stops_if_the_required_checkpoint_is_missing(server):
    with pytest.raises(FileNotFoundError, match=r"Port.*checkpoint_toy_model_1"):
        _aggregate(server, 3, (1, 2, [2.0, -1.0]))
