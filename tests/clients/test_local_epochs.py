"""Local assignments reach the edge, the trainer and the resulting report."""

import asyncio
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from plato import client as launcher
from plato.callbacks.trainer import TrainerCallback
from plato.clients import edge, simple
from plato.config import Config
from plato.servers import fedavg_cs
from tests.test_utils.fakes import FakeDatasource, FakeModel, train

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.mark.parametrize("custom", [False, True])
def test_edge_uses_local_rounds_before_configuring_either_peer(
    temp_config, monkeypatch, custom
):
    temp_config.algorithm.update(cross_silo=True, total_silos=1, local_rounds=4)
    temp_config.trainer.rounds = 3
    observed = []

    def configure(peer):
        observed.append(Config().trainer.rounds)

    async def start_client(client):
        configure(client)

    def start(server, port):
        loop = asyncio.get_event_loop()
        loop.call_soon(loop.stop)
        loop.run_forever()

    monkeypatch.setattr(fedavg_cs.Server, "configure", configure)
    monkeypatch.setattr(fedavg_cs.Server, "start", start)
    monkeypatch.setattr(edge.Client, "start_client", start_client)
    if custom:
        launcher.run(3, 8343, edge_server=fedavg_cs.Server, edge_client=edge.Client)
    else:
        launcher.run(3, 8343)
    assert observed == [4, 4]
    assert temp_config.trainer.rounds == 4
    assert not hasattr(Config, "trainer") and not hasattr(temp_config, "config")


class EpochRecorder(TrainerCallback):
    """Observe actual epochs in either the client or its training child."""

    def on_train_epoch_end(self, trainer, config, **kwargs):
        active = Config()
        assert active.trainer.epochs == config["epochs"]
        assert active.params["session_id"] == "local-epochs"
        assert active.client_sleep_times is not None
        assert active.client_sleep_times.tolist() == [1.0, 1.0]
        with Path(active.params["base_path"], "epochs").open("a") as stream:
            print(trainer.current_epoch, file=stream)


@pytest.mark.parametrize("spawn", [False, True])
@pytest.mark.parametrize("method", ["fednova", "tempo"])
def test_client_trains_and_reports_assigned_epochs(
    temp_config, monkeypatch, spawn, method
):
    temp_config.clients.update(
        sleep_simulation=True, avg_training_time=2, max_sleep_time=1
    )
    temp_config.simulate_client_speed().fill(1)
    temp_config.params["session_id"] = "local-epochs"
    if spawn:
        temp_config.trainer.max_concurrency = 1

    if method == "tempo":
        monkeypatch.syspath_prepend(str(EXAMPLES / "three_layer_fl/tempo"))
        temp_config.algorithm.update(cross_silo=True, total_silos=2, local_rounds=4)
        temp_config.args.id, temp_config.args.port = 4, 8344
        server = importlib.import_module("tempo_server").Server()
        strategy = importlib.import_module("tempo_edge").TempoEdgeLifecycleStrategy()
        strategy.process_server_response(
            SimpleNamespace(client_id=4, server=server), {"local_epoch_num": [2, 3]}
        )
        assert server.get_logged_items()["local_epoch_num"] == 3
        response = server.customize_server_response({}, client_id=2)
        assert response["local_epoch_num"] == 3
        temp_config.args.id, temp_config.args.port = 2, None
        temp_config.trainer = temp_config.trainer._replace(epochs=1)
        lifecycle = importlib.import_module("tempo_client").TempoLifecycleStrategy()
        client = simple.Client(
            model=FakeModel,
            lifecycle_strategy=lifecycle,
            trainer_callbacks=[EpochRecorder],
        )
        lifecycle.process_server_response(client, response)
        expected = 3
    else:
        monkeypatch.syspath_prepend(str(EXAMPLES / "server_aggregation/fednova"))
        temp_config.algorithm.update(pattern="uniform_random", max_local_epochs=2)
        strategy = importlib.import_module("fednova_client").FedNovaTrainingStrategy()
        client = simple.Client(
            model=FakeModel,
            training_strategy=strategy,
            trainer_callbacks=[EpochRecorder],
        )
        expected = 2

    client.configure()
    client.trainset = FakeDatasource().get_train_set()
    client.sampler = [0, 1]
    client.current_round = 1
    report, _ = asyncio.run(train(client))
    if method == "fednova":
        assert report.epochs == expected
    assert report.training_time == 3 * expected
    recorded = Path(temp_config.params["base_path"], "epochs").read_text().splitlines()
    assert list(map(int, recorded)) == list(range(1, expected + 1))
