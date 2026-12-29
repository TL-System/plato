"""One simulated worker answers urgent requests for the clients it trained."""

import asyncio
import importlib
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from plato.callbacks.client import ClientCallback
from plato.clients import fedavg_personalized, simple
from plato.config import Config
from plato.processors import base as processor_base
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


def train(worker, client_id, weight, current_round=1, wrap=lambda weights: weights):
    async def action():
        core = worker._composable
        await core.on_payload_to_arrive(
            {"id": client_id, "current_round": current_round, "session_id": "test"}
        )
        start = {"weight": torch.full((2, 4), weight), "bias": torch.zeros(2)}
        await core.handle_server_payload(serialize_tree(wrap(start)))

    return sent(worker, action)


def ask(worker, client_id, moment=1000.0):
    request = {"client_id": client_id, "time": moment}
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


def test_early_answer_does_not_change_the_next_normal_one(tmp_path):
    def play(asked, root):
        root.mkdir()
        config = build_minimal_config(rounds=3)
        config["clients"].update(comm_simulation=False, do_test=True)
        config["server"]["request_update"] = True
        config["trainer"].update(epochs=2, preserve_optimizer_state=True)
        config["parameters"]["optimizer"]["momentum"] = 0.9
        with configure_environment(config, runtime_root=root):
            worker = simple.Client(
                model=lambda: torch.nn.Linear(4, 2), datasource=FakeDatasource
            )
            train(worker, 1, 1.0)
            state = Path(Config.params["model_path"]) / "private"
            before = {p: p.read_bytes() for p in state.rglob("*") if p.is_file()}
            if asked:
                ask(worker, 1, 0.0)
            after = {p: p.read_bytes() for p in state.rglob("*") if p.is_file()}
            assert before and before == after
            return train(worker, 1, 2.0, current_round=2)

    plain, asked = play(False, tmp_path / "a"), play(True, tmp_path / "b")
    for name, value in plain[1].items():
        assert value.equal(asked[1][name])
    for name in ("client_id", "num_samples", "accuracy", "train_loss"):
        assert getattr(plain[0], name) == getattr(asked[0], name)
    assert asked[0].update_response is False


class Recorder:
    """Write down the order of the steps that lead to an upload."""

    def __init__(self, client):
        self.steps = []
        steps = self.steps

        class Callback(ClientCallback):
            def on_outbound_ready(self, client, report, outbound_processor):
                steps.append(("callback", client.client_id, client.current_round))
                outbound_processor.processors.insert(0, Processor())

        class Processor(processor_base.Processor):
            def process(self, data):
                steps.append(("processor", sorted(data)))
                return data

        client.add_callbacks([Callback])


def feddf_client(monkeypatch):
    folder = Path(__file__).parents[2] / "examples/server_aggregation/feddf"
    monkeypatch.syspath_prepend(str(folder))
    strategy = importlib.import_module("feddf_client").FedDFTrainingStrategy()
    return {"training_strategy": strategy}, simple.Client


METHODS = {
    "weights": (lambda _: ({}, simple.Client), ["bias", "weight"]),
    "private layers": (
        lambda _: ({}, fedavg_personalized.Client),
        ["bias", "weight"],
    ),
    "logits": (feddf_client, ["logits"]),
}


@pytest.mark.parametrize("method", METHODS)
def test_both_answers_take_the_same_steps(method, tmp_path, monkeypatch):
    make, names = METHODS[method]
    config = build_minimal_config()
    config["clients"]["comm_simulation"] = False
    config["server"]["request_update"] = True
    with configure_environment(config, runtime_root=tmp_path):
        strategies, base = make(monkeypatch)

        class Hooked(base):
            def outbound_ready(self, report, outbound_processor):
                recorder.steps.append(("hook", self.client_id, self.current_round))

        # The personalized client does not take strategies.
        client = Hooked(
            model=lambda: torch.nn.Linear(4, 2), datasource=FakeDatasource, **strategies
        )
        recorder = Recorder(client)

        def wrap(weights):
            if method != "logits":
                return weights
            return {"weights": weights, "proxy_inputs": torch.ones(3, 4)}

        train(client, 1, 1.0, wrap=wrap)
        normal, recorder.steps[:] = list(recorder.steps), []
        train(client, 2, 2.0, current_round=2, wrap=wrap)
        recorder.steps.clear()
        report, payload = ask(client, 1)
        assert recorder.steps == normal
        assert normal == [("hook", 1, 1), ("callback", 1, 1), ("processor", names)]
        assert sorted(payload) == names
        assert report.processing_time > 0
