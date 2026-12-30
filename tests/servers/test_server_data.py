"""A server opens the data only for a test of its own."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import TensorDataset

from plato.config import Config
from plato.datasources import registry
from plato.servers import fedavg, fedavg_cs, split_learning


class SplitModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.front, self.back = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        self.layers, self.cut_layer = ["front", "back"], "front"


def configured(kind):
    """Return the class of a server, and set up the process that runs it."""
    config = Config()
    if kind in ("central", "edge"):
        config.algorithm.update(cross_silo=True, total_silos=1, local_rounds=1)
        config.args.id = 3 if kind == "edge" else None
        config.args.port = 8221 if kind == "edge" else None
        return lambda: fedavg_cs.Server(model=lambda: torch.nn.Linear(2, 2))
    config.args.id = None
    if kind == "split":
        config.clients.per_round = 1
        config.trainer.type = config.algorithm.type = "split_learning"
        return lambda: split_learning.Server(model=SplitModel)
    return lambda: fedavg.Server(model=lambda: torch.nn.Linear(2, 2))


CASES: list[tuple[str, bool | None, bool]] = [
    (kind, chosen, bool(chosen))
    for kind in ("plain", "central", "edge", "split")
    for chosen in (False, True)
]
# Without a setting, only a server without edge servers tests.
CASES += [("plain", None, True), ("central", None, False), ("edge", None, False)]


@pytest.mark.parametrize("kind, chosen, tests", CASES)
def test_only_a_server_that_tests_opens_data(temp_config, monkeypatch, kind, chosen, tests):
    rows = TensorDataset(torch.zeros(4, 2), torch.zeros(4, dtype=torch.long))
    source = SimpleNamespace(get_test_set=lambda: rows)
    opened = Mock(return_value=source)
    monkeypatch.setattr(registry, "get", opened)
    build = configured(kind)
    # The other level does the opposite. This one must not follow it.
    own, other = ("edge_do_test", "do_test")[:: 1 if kind == "edge" else -1]
    Config().server[other] = not tests
    if chosen is not None:
        Config().server[own] = chosen

    server = build()
    server.configure()
    assert opened.call_args_list == ([((), {"client_id": 0})] if tests else [])

    trainer = server.require_trainer()
    monkeypatch.setattr(trainer, "test", Mock(return_value=0.75))
    if kind == "split":
        monkeypatch.setattr(server, "phase", "prompt", raising=False)
    asyncio.run(server._evaluate_model())
    assert trainer.test.called is tests
    if tests:
        trainer.test.assert_called_once_with(rows, server.testset_sampler)
        assert server.accuracy == 0.75
