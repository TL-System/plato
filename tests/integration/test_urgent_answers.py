"""One simulated worker answers urgent requests for the clients it trained."""

import asyncio
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from plato.clients import simple
from plato.config import Config
from plato.serialization.safetensor import deserialize_tree, serialize_tree
from tests.integration.utils import build_minimal_config, configure_environment
from tests.test_utils.fakes import FakeDatasource


class Client(simple.Client):
    """Report a different sample count for every logical client."""

    def customize_report(self, report):
        report.num_samples = 10 * self.client_id
        return report


@pytest.fixture
def worker(tmp_path):
    config = build_minimal_config()
    config["clients"]["comm_simulation"] = False
    config["server"]["request_update"] = True
    with configure_environment(config, runtime_root=tmp_path):
        yield Client(model=lambda: torch.nn.Linear(4, 2), datasource=FakeDatasource)


def sent(worker, action):
    """Run one handler and return the report and weights that it uploads."""
    emit = AsyncMock()
    worker.sio = worker._composable.context.sio = SimpleNamespace(sid="a", emit=emit)
    asyncio.run(action())
    events = [call.args for call in emit.await_args_list]
    report = next(data["report"] for name, data in events if name == "client_report")
    raw = b"".join(data["data"] for name, data in events if name == "chunk")
    return pickle.loads(report), deserialize_tree(pickle.loads(raw))


def train(worker, client_id, weight):
    async def action():
        core = worker._composable
        await core.on_payload_to_arrive(
            {"id": client_id, "current_round": 1, "session_id": "test"}
        )
        start = {"weight": torch.full((2, 4), weight), "bias": torch.zeros(2)}
        await core.handle_server_payload(serialize_tree(start))

    return sent(worker, action)


def ask(worker, client_id):
    request = {"client_id": client_id, "time": 1000.0}
    return sent(worker, lambda: worker._composable.on_request_update(request))


def test_answer_uses_the_latest_training_of_a_client(worker):
    train(worker, 1, 1.0)
    root = Path(Config.params["model_path"])
    (slow,) = root.glob("1_1_*.safetensors")
    # The earlier training took longer, so its snapshot has the later time.
    slow.rename(root / "1_1_900.0.safetensors")
    _, trained = train(worker, 1, 50.0)
    _, answer = ask(worker, 1)
    assert answer["weight"].equal(trained["weight"])
    assert len(list(root.glob("1_1_*.safetensors"))) == 1


def test_answer_keeps_the_report_of_the_requested_client(worker):
    original, _ = train(worker, 1, 1.0)
    train(worker, 2, 2.0)
    report, _ = ask(worker, 1)
    assert report.update_response and report.client_id == 1
    assert report.num_samples == original.num_samples == 10
    assert report.training_time == original.training_time


def test_two_workers_can_clear_the_same_snapshots(worker, monkeypatch):
    train(worker, 1, 1.0)
    root = Path(Config.params["model_path"])
    unlink = os.remove

    def remove_after_the_other_worker(path):
        unlink(path)
        unlink(path)

    monkeypatch.setattr("plato.clients.base.os.remove", remove_after_the_other_worker)
    worker._clear_checkpoint_files()
    assert not list(root.glob("1_1_*"))
