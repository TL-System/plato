"""One simulated worker answers urgent requests for the clients it trained."""

import asyncio
import importlib
import math
import os
import pickle
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from plato.callbacks.client import ClientCallback
from plato.callbacks.trainer import TrainerCallback
from plato.clients import fedavg_personalized, simple
from plato.config import Config
from plato.processors import base as processor_base
from plato.serialization.safetensor import deserialize_tree, serialize_tree
from plato.utils.checkpoint_paths import snapshot_details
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
    worker.sio = SimpleNamespace(sid="a", emit=emit)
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
    root = Path(Config().params["model_path"])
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


@pytest.mark.parametrize("method", ["diff_privacy", "gan"])
def test_answer_for_first_client_during_second_clients_training(
    method, tmp_path, monkeypatch
):
    config = build_minimal_config(trainer_type=method)
    config["clients"]["comm_simulation"] = False
    config["server"]["request_update"] = True
    config["trainer"]["epochs"] = 2
    answers = []

    class Request(TrainerCallback):
        def on_train_epoch_end(self, trainer, config, **kwargs):
            assert trainer.context.model is trainer.model is client.algorithm.model
            if trainer.client_id == 2 and trainer.current_epoch == 1:
                active, connection = trainer.model, client.sio
                try:
                    answers.append(ask(client, 1))
                finally:
                    client.sio = connection
                assert trainer.model is active and trainer.client_id == 2

    if method == "gan":
        from plato.algorithms import fedavg_gan
        from plato.trainers import gan
        from plato.trainers.strategies.testing import DefaultTestingStrategy
        from tests.trainers.test_private_training import TinyGAN

        monkeypatch.setattr(gan, "GANTestingStrategy", DefaultTestingStrategy)
        make_client = partial(
            simple.Client,
            model=TinyGAN,
            algorithm=fedavg_gan.Algorithm,
            datasource=lambda: FakeDatasource(input_dim=2),
        )

        def wrap(_):
            model = TinyGAN()
            return model.generator.state_dict(), model.discriminator.state_dict()

    else:
        pytest.importorskip("opacus", reason="Private training requires Opacus")
        config["trainer"]["dp_epsilon"] = 50.0
        make_client = partial(
            simple.Client,
            model=lambda: torch.nn.Linear(4, 2),
            datasource=FakeDatasource,
        )

        def wrap(weights):
            return weights

    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(17)
        client = make_client(trainer_callbacks=[Request])
        _, first = train(client, 1, 1.0, wrap=wrap)
        _, second = train(client, 2, 2.0, wrap=wrap)
        ((report, answer),) = answers
        assert report.client_id == 1 and report.update_response
        torch.testing.assert_close(answer, first, rtol=0, atol=0)
        torch.testing.assert_close(client.algorithm.extract_weights(), second)
        if method == "diff_privacy":
            assert set(answer) == set(second) == {"weight", "bias"}


def test_two_workers_can_clear_the_same_snapshots(worker, monkeypatch):
    train(worker, 1, 1.0)
    root = Path(Config().params["model_path"])
    unlink = os.remove

    def remove_after_the_other_worker(path):
        unlink(path)
        unlink(path)

    monkeypatch.setattr("plato.clients.base.os.remove", remove_after_the_other_worker)
    worker._clear_checkpoint_files()
    assert not list(root.glob("1_1_*"))


EPOCHS = 5


@pytest.fixture
def slow_worker(tmp_path):
    """Each epoch takes a simulated time that differs between the clients."""
    config = build_minimal_config()
    config["clients"].update(
        comm_simulation=False,
        do_test=True,
        speed_simulation=True,
        sleep_simulation=True,
        avg_training_time=1.0,
        outbound_processors=["unstructured_pruning", "safetensor_encode"],
    )
    config["server"]["request_update"] = True
    config["trainer"]["epochs"] = EPOCHS
    with configure_environment(config, runtime_root=tmp_path):
        yield simple.Client(
            model=lambda: torch.nn.Linear(4, 2),
            datasource=FakeDatasource,
            callbacks=[Witness],
        )


class Witness(ClientCallback):
    """Remember whom the callback and the processors belong to."""

    def __init__(self):
        self.seen = []

    def on_outbound_ready(self, client, report, outbound_processor):
        owners = {
            processor.client_id
            for processor in outbound_processor.processors
            if vars(processor).get("client_id")
        }
        self.seen.append((client.client_id, client.current_round, owners))


@pytest.mark.parametrize(("moment", "epoch"), [(0.5, 1), (1.5, 1), (2.5, 2), (4.5, 4)])
def test_early_answer_belongs_to_the_client_and_the_moment(slow_worker, moment, epoch):
    original, _ = train(slow_worker, 1, 1.0)
    train(slow_worker, 2, 50.0, current_round=2)
    kept = pickle.dumps(slow_worker.state["reports"][1])
    active = {k: v.clone() for k, v in slow_worker.trainer.model.state_dict().items()}

    time_per_epoch = original.training_time / EPOCHS
    _, _, inbound = slow_worker.state["visits"][1]
    report, answer = ask(slow_worker, 1, inbound + moment * time_per_epoch)

    # Every value is one that this client had at the end of that epoch.
    (saved,) = Path(Config().params["model_path"]).glob(f"1_{epoch}_*.safetensors")
    finished = deserialize_tree(saved.read_bytes())
    remaining = answer["weight"] != 0
    assert remaining.sum() == 6  # Pruning removes 20% of the 8 weights.
    assert answer["weight"][remaining].equal(finished["weight"][remaining])
    assert answer["bias"].equal(finished["bias"])
    assert float(saved.name.split("_")[2].removesuffix(".safetensors")) == (
        pytest.approx(epoch * time_per_epoch)
    )

    assert report.update_response and report.client_id == 1
    assert report.training_time == pytest.approx(moment * time_per_epoch)
    assert math.isnan(report.accuracy) and not math.isnan(original.accuracy)
    assert original.train_loss is not None
    assert getattr(report, "train_loss", None) is None

    # The callbacks and the processors saw the first client in its round.
    witness = slow_worker.callback_handler.callbacks[-1]
    assert witness.seen == [(1, 1, {1}), (2, 2, {2}), (1, 1, {1})]

    # The worker is still the second client, with its own model and reports.
    assert (slow_worker.client_id, slow_worker.current_round) == (2, 2)
    assert pickle.dumps(slow_worker.state["reports"][1]) == kept
    for name, value in slow_worker.trainer.model.state_dict().items():
        assert value.equal(active[name])


def test_saved_epochs_and_the_report_share_the_measured_clock(tmp_path):
    class SlowStart(TrainerCallback):
        def on_train_run_start(self, trainer, config, **kwargs):
            time.sleep(0.2)

    config = build_minimal_config()
    config["clients"].update(comm_simulation=False)
    config["server"]["request_update"] = True
    config["trainer"]["epochs"] = 2
    with configure_environment(config, runtime_root=tmp_path):
        worker = simple.Client(
            model=lambda: torch.nn.Linear(4, 2),
            datasource=FakeDatasource,
            trainer_callbacks=[SlowStart],
        )
        report, _ = train(worker, 1, 1.0)
        details = map(snapshot_details, os.listdir(Config().params["model_path"]))
        first, last = sorted({epoch[2] for epoch in details if epoch})
    # The report counts the slow start, so the epochs must count it, too.
    assert 0.2 < first < last < report.training_time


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
            state = Path(Config().params["model_path"]) / "private"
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
            def inbound_received(self, inbound_processor):
                self.download_time = self.client_id / 10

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

        first, _ = train(client, 1, 1.0, wrap=wrap)
        normal, recorder.steps[:] = list(recorder.steps), []
        second, _ = train(client, 2, 2.0, current_round=2, wrap=wrap)
        recorder.steps.clear()
        report, payload = ask(client, 1)
        assert recorder.steps == normal
        assert normal == [("hook", 1, 1), ("callback", 1, 1), ("processor", names)]
        assert sorted(payload) == names
        assert report.processing_time > 0
        assert report.comm_time == first.comm_time == 0.1
        assert second.comm_time == 0.2
