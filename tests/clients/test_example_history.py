"""Client model history follows logical clients when workers are reused."""

import asyncio
import copy
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import TensorDataset

from plato.algorithms import fedavg
from plato.callbacks.trainer import TrainerCallback
from plato.clients.strategies.base import ClientContext
from plato.config import Config
from plato.processors.pipeline import Processor
from plato.trainers.composable import ComposableTrainer

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_moon_uses_only_the_clients_last_two_models(temp_config, monkeypatch):
    Config().params["session_id"] = "test"
    monkeypatch.syspath_prepend(str(EXAMPLES / "server_aggregation/moon"))
    moon = importlib.import_module("moon_client")
    trainer = importlib.import_module("moon_trainer").Trainer
    observed = []

    class Observe(TrainerCallback):
        def on_train_run_start(self, trainer, config, **kwargs):
            negatives = trainer.context.state["moon_prev_models"]
            observed.append(
                [model.classifier.bias.detach().clone() for model in negatives]
            )

    torch.manual_seed(7)
    context = ClientContext()
    context.trainer = trainer(callbacks=[Observe])
    # A shared layer has two names in a snapshot but travels only once.
    context.trainer.model.shared = context.trainer.model.classifier
    context.algorithm = fedavg.Algorithm(context.trainer)
    context.trainset = TensorDataset(torch.randn(2, 1, 28, 28), torch.tensor([0, 1]))
    context.sampler = range(2)
    worker = moon.MoonTrainingStrategy(buffer_size=2)
    other_worker = copy.deepcopy(worker)

    def train(client_id, strategy=worker):
        context.client_id = client_id
        context.trainer.set_client_id(client_id)
        _, weights = asyncio.run(strategy.train(context))
        return weights["classifier.bias"]

    first = train(1)
    second = train(2)
    third = train(1)
    fourth = train(1, other_worker)
    train(1)
    train(2, other_worker)
    torch.testing.assert_close(
        observed, [[], [], [first], [first, third], [third, fourth], [second]]
    )
    # The process can outlive the server and serve its next run.
    Config().params["session_id"] = "new"
    train(1)
    assert observed[-1] == []


def test_fedema_mixes_only_the_clients_own_snapshot(temp_config, monkeypatch):
    Config().params["session_id"] = "test"
    monkeypatch.syspath_prepend(str(EXAMPLES / "ssl/fedema"))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    module = importlib.import_module("fedema_callback")
    callback = module.FedEMACallback()
    temp_config.algorithm.encoder_layer_names = ["encoder"]
    temp_config.trainer.rounds = 3

    def make_worker():
        model = torch.nn.Module()
        model.encoder = torch.nn.Linear(1, 1, bias=False)
        return ComposableTrainer(
            model=model, model_update_strategy=module.FedEMAState(torch.nn.Linear(1, 2))
        )

    first, other_worker = make_worker(), make_worker()

    def exchange(client_id, trained_weight, worker=first, rate=0.25, round_=1):
        worker.set_client_id(client_id)
        client = SimpleNamespace(client_id=client_id, current_round=round_, trainer=worker)
        inbound = Processor([])
        callback.on_inbound_received(client, inbound)
        incoming = inbound.process([{"encoder.weight": torch.tensor([[4.0]])}, rate])
        worker.require_model().load_state_dict(incoming)
        worker.current_round = round_
        worker._set_run_context()
        worker._load_private_state()
        weight = worker.require_model().get_parameter("encoder.weight")
        received = weight.item()
        with torch.no_grad():
            weight.fill_(trained_weight)
        worker._accept_result()
        return received

    assert exchange(1, 2.0, rate=0) == 4.0
    assert exchange(2, 6.0) == 4.0
    assert exchange(1, 1.0, round_=2) == 3.0
    assert exchange(1, 1.0, other_worker, round_=2) == 3.0  # retry
    assert exchange(2, 8.0, other_worker, round_=2) == 5.0
    assert exchange(1, 9.0, other_worker, round_=3) == 1.75
    # Personalization freezes the global encoder, also for a returning client.
    assert exchange(1, 9.0, round_=temp_config.trainer.rounds + 1) == 4.0
    # The process can outlive the server and serve its next run.
    Config().params["session_id"] = "new"
    assert exchange(1, 2.0) == 4.0


def test_fedema_distance_ignores_batch_norm_buffers(temp_config, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / "ssl/fedema"))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    server_module = importlib.import_module("fedema_server")
    callback = importlib.import_module("fedema_callback")
    temp_config.algorithm.encoder_layer_names = ["encoder"]
    temp_config.algorithm.adaptive_divergence_scale = True
    temp_config.algorithm.divergence_scale_tau = 0.5

    model = torch.nn.Module()
    encoder = torch.nn.BatchNorm1d(1)
    model.encoder = encoder
    model.momentum_encoder = copy.deepcopy(encoder)
    local = copy.deepcopy(model.state_dict())
    local["encoder.weight"] += 0.03
    local["encoder.bias"] += 0.04
    local["encoder.running_mean"] += 5
    local["encoder.running_var"] += 10
    local["encoder.num_batches_tracked"] += 100
    local["momentum_encoder.weight"] += 20

    trainer = ComposableTrainer(model=model)
    server = server_module.Server(model=model)
    server.algorithm = fedavg.Algorithm(trainer)
    report = SimpleNamespace(client_id=1)
    server.weights_aggregated([SimpleNamespace(report=report, payload=local)])
    # The distance is sqrt(0.03² + 0.04²) = 0.05, so the scale is 0.5 / 0.05.
    scale = server.server_payload(1)[1]
    torch.testing.assert_close(scale, torch.tensor(10.0))

    trainer.context.state["fedema_scale"] = scale
    state = callback.FedEMAState(torch.nn.Identity())
    state.load_private_state({"model": local, "head": {}}, trainer.context)
    torch.testing.assert_close(encoder.bias, torch.tensor([0.02]))


def test_fedema_measures_each_client_once_after_its_first_round(
    temp_config, monkeypatch
):
    monkeypatch.syspath_prepend(str(EXAMPLES / "ssl/fedema"))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    module = importlib.import_module("fedema_server")
    temp_config.algorithm.encoder_layer_names = ["encoder"]
    temp_config.algorithm.adaptive_divergence_scale = True
    temp_config.algorithm.divergence_scale_tau = 0.5
    model = torch.nn.Module()
    encoder = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(encoder.weight)
    model.encoder = encoder
    server = module.Server(model=model)
    server.algorithm = fedavg.Algorithm(ComposableTrainer(model=model))

    def scale_after(round_, client_id, distance):
        server.current_round = round_
        payload = {"encoder.weight": torch.full((1, 1), distance)}
        report = SimpleNamespace(client_id=client_id)
        server.weights_aggregated([SimpleNamespace(report=report, payload=payload)])
        return float(server.server_payload(client_id)[1])

    assert scale_after(1, 1, 1.0) == 0.5
    assert scale_after(2, 1, 2.0) == 0.5
    # The first round of another client can come late.
    assert scale_after(9, 2, 2.0) == 0.25
    assert scale_after(10, 2, 1.0) == 0.25
    assert scale_after(10, 1, 4.0) == 0.5


def test_history_is_shared_only_within_the_run(temp_config):
    Config().params["session_id"] = "test"
    from plato.callbacks.server import ClientModelHistory

    history = ClientModelHistory()
    worker = copy.deepcopy(history)
    path = worker.path_for(1)
    path.write_bytes(b"client one")
    assert history.path_for(1).read_bytes() == b"client one"

    another_run = ClientModelHistory()
    assert not another_run.path_for(1).exists()
    history.on_server_will_close(None)
    assert not path.exists()
    another_run.on_server_will_close(None)
