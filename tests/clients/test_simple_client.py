"""End-to-end smoke tests for the strategy-based client runtime."""

import asyncio
import copy
import math
from dataclasses import dataclass
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest
import socketio
import torch
from aiohttp import test_utils, web
from torch.utils.data import Dataset

from plato import client as client_launcher
from plato.algorithms import fedavg
from plato.clients import simple, strategies
from plato.clients.composable import ComposableClientEvents
from plato.config import Config
from plato.servers import fedavg as fedavg_server
from plato.servers.base import ServerEvents
from plato.trainers.composable import ComposableTrainer
from tests.test_utils.fakes import train


class ToyDataset(Dataset):
    """Simple dataset with deterministic feature-label pairs."""

    def __init__(self, length: int = 8, input_dim: int = 4):
        torch.manual_seed(42)
        self.inputs = torch.randn(length, input_dim)
        self.labels = torch.randint(0, 2, (length,))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.labels[index]


@dataclass
class ToyDatasource:
    """Datasource compatible with the default lifecycle strategy."""

    train_length: int = 8
    test_length: int = 4

    def __post_init__(self):
        self._train = ToyDataset(self.train_length)
        self._test = ToyDataset(self.test_length)

    def num_train_examples(self):
        return len(self._train)

    def get_train_set(self):
        return self._train

    def get_test_set(self):
        return self._test


def _build_client(**kwargs):
    """Instantiate a client wired with custom model, datasource, and trainer."""
    return simple.Client(
        model=torch.nn.Linear(4, 2),
        datasource=ToyDatasource,
        trainer=ComposableTrainer,
        algorithm=lambda trainer: fedavg.Algorithm(trainer),
        **kwargs,
    )


@pytest.mark.parametrize("setting", ["dp_epsilon", "dp_custom"])
def test_dp_setting_requires_a_private_trainer(temp_config, setting):
    temp_config.trainer[setting] = 0
    client = simple.Client(model=torch.nn.Linear(4, 2))
    with pytest.raises(ValueError, match=rf"trainer\.{setting}.*basic\.Trainer"):
        client.configure()


def test_injected_trainer_cannot_replace_requested_privacy(temp_config):
    temp_config.trainer.type = "diff_privacy"
    client = _build_client()
    with pytest.raises(ValueError, match="diff_privacy.*ComposableTrainer"):
        client.configure()


def test_lifecycle_checks_the_trainer_it_keeps(temp_config):
    pytest.importorskip("opacus", reason="The base environment omits private training")
    from plato.trainers.diff_privacy import Trainer

    temp_config.trainer.dp_epsilon = 5
    client = simple.Client(model=torch.nn.Linear(4, 2), trainer=Trainer)
    client.configure()
    assert isinstance(client.trainer, Trainer)
    client.trainer = ComposableTrainer(model=client.trainer.model)
    with pytest.raises(ValueError, match="dp_epsilon.*ComposableTrainer"):
        client.configure()


STRATEGIES = {
    "lifecycle_strategy": (
        strategies.DefaultLifecycleStrategy,
        "process_server_response",
    ),
    "payload_strategy": (strategies.DefaultPayloadStrategy, "handle_server_payload"),
    "training_strategy": (strategies.DefaultTrainingStrategy, "train"),
    "reporting_strategy": (strategies.DefaultReportingStrategy, "build_report"),
    "communication_strategy": (
        strategies.DefaultCommunicationStrategy,
        "send_report_and_payload",
    ),
}


async def _socket_round(client):
    """Run both ends in one loop, letting the test server own shutdown."""
    server = fedavg_server.Server(model=lambda: torch.nn.Linear(4, 2))
    server.configure()
    initial = server.require_algorithm().extract_weights()
    stopped = asyncio.get_running_loop().create_future()

    def stop(error=None):
        server._closing = True
        stopped.set_result(error)

    server._stop = stop
    app = web.Application()
    server.sio = socketio.AsyncServer()
    server.sio.register_namespace(ServerEvents("/", server))
    server.sio.attach(app)
    client_launcher._prepare_client(client)
    async with asyncio.timeout(20), test_utils.TestServer(app) as site:
        Config().server.port = site.port
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(client.start_client())
            try:
                if error := await stopped:
                    raise error
            finally:
                await server._shutdown(app)

    assert server.current_round == 1
    assert server.total_samples == 4
    assert server.updates[0].report.train_loss == client.latest_report.train_loss
    trained = server.require_algorithm().extract_weights()
    assert not torch.equal(trained["weight"], initial["weight"])
    torch.testing.assert_close(trained, client.algorithm.extract_weights())


class CopyTrainer(ComposableTrainer):
    """Train a copy through the model that strategies see."""

    def train_model(self, config, trainset, sampler, **kwargs):
        self.model = copy.deepcopy(self._require_model())
        model = self.context.model
        assert model is not None
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        batches = self.data_loader_strategy.create_train_loader(
            trainset, sampler, config["batch_size"], self.context
        )
        for inputs, labels in batches:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(inputs), labels)
            loss.backward()
            optimizer.step()
            self.run_history.update_metric("train_loss", loss.item())


@pytest.mark.parametrize("spawn", [False, True], ids=["inline", "spawn"])
def test_server_receives_the_copy_trained_by_the_client(temp_config, spawn):
    temp_config.server.update(disable_clients=True, do_test=False)
    temp_config.clients.update(total_clients=1, per_round=1, shutdown_delay=0)
    if spawn:
        temp_config.trainer.max_concurrency = 1
    torch.manual_seed(17)
    client = simple.Client(
        model=torch.nn.Linear(4, 2), datasource=ToyDatasource, trainer=CopyTrainer
    )
    asyncio.run(_socket_round(client))
    trainer = client.trainer
    assert trainer.context.model is trainer.model is client.algorithm.model


@pytest.mark.parametrize("override", [None, *STRATEGIES])
def test_client_strategy_in_socket_round(temp_config, override):
    Config().server.update(disable_clients=True, do_test=False)
    Config().clients.update(total_clients=1, per_round=1, shutdown_delay=0)
    torch.manual_seed(17)
    supplied = {}
    if override:
        default, method = STRATEGIES[override]
        supplied[override] = Mock(wraps=default())
    client = _build_client(**supplied)

    for name, (default, _) in STRATEGIES.items():
        strategy = getattr(client, name)
        if name == override:
            assert strategy is supplied[name]
        else:
            assert type(strategy) is default

    asyncio.run(_socket_round(client))
    if override:
        getattr(supplied[override], method).assert_called_once()


def test_none_builds_fresh_defaults_in_setup_order(temp_config, monkeypatch):
    calls = []
    monkeypatch.setattr(
        strategies.ClientStrategy, "setup", lambda self, context: calls.append(self)
    )
    first = _build_client(**dict.fromkeys(STRATEGIES))
    second = _build_client()
    assert calls == [
        getattr(client, name) for client in (first, second) for name in STRATEGIES
    ]
    for name, (default, _) in STRATEGIES.items():
        assert type(getattr(first, name)) is default
        assert getattr(first, name) is not getattr(second, name)


def test_simple_client_trains_with_default_strategies(temp_config):
    """A simple client should complete one training round using the strategy stack."""
    Config().trainer = Config().trainer._replace(epochs=1, batch_size=2)

    client = _build_client()

    # Assign identifiers expected by the client runtime.
    client.client_id = 1
    client.current_round = 1

    # Prepare data and runtime components.
    client.lifecycle_strategy.load_data(client)
    client.configure()
    client.lifecycle_strategy.allocate_data(client)

    report, payload = asyncio.run(train(client))

    assert report.client_id == 1
    # With partition_size=4 each client receives four samples.
    assert report.num_samples == 4
    assert math.isnan(report.accuracy)
    history = client.trainer.run_history
    assert report.train_loss == history.get_latest_metric("train_loss")
    assert isinstance(payload, dict)
    assert all(isinstance(value, torch.Tensor) for value in payload.values())


@pytest.mark.parametrize("delete_all", [True, False])
def test_empty_partition_reports_zero_on_a_nonempty_dataset(temp_config, delete_all):
    from plato.clients.strategies.unlearning import _RetainedPartition

    client = _build_client()
    client.lifecycle_strategy.load_data(client)
    client.configure()
    client.lifecycle_strategy.allocate_data(client)
    assert len(client.trainset) == 8
    client.sampler = _RetainedPartition(client.sampler, 1.0) if delete_all else []

    report, _ = asyncio.run(train(client))

    assert type(report.num_samples) is int and report.num_samples == 0
    assert client.trainer.context.state["num_samples"] == 0
    assert len(client.trainer.train_loader) == 0
    assert client.trainer.context.state["local_optimizer_steps"] == 0


@pytest.mark.parametrize(
    "dataset, expected", [([1], 1), (None, 0)],
)
def test_report_without_a_countable_sampler_is_still_integral(
    temp_config, dataset, expected
):
    client = _build_client()
    client.configure()
    client.sampler = None
    client.trainset = dataset
    client.trainer.train = Mock(return_value=1)
    report, _ = asyncio.run(train(client))
    assert type(report.num_samples) is int and report.num_samples == expected


def test_skipped_test_does_not_report_zero(temp_config):
    Config().clients.do_test = True
    Config().clients.test_interval = 2
    client = _build_client()
    client.configure()
    client.current_round = 1
    client.trainer.train = Mock(return_value=1)
    report, _ = asyncio.run(train(client))
    assert math.isnan(report.accuracy)


def test_negative_delay_never_shortens_reported_training_time(temp_config):
    temp_config.clients.update(
        sleep_simulation=True,
        avg_training_time=1,
        simulation_distribution=Config.node_from_dict(
            {"distribution": "uniform", "low": -3, "high": -2}
        ),
    )
    temp_config.trainer.epochs = 2
    client = _build_client()
    client.configure()
    client.trainer.train = Mock(return_value=7.0)
    report, _ = asyncio.run(train(client))
    assert report.training_time == 2


@pytest.mark.parametrize("cross_silo", [False, True])
def test_interval_does_not_skip_the_personalization_round(temp_config, cross_silo):
    """An edge server counts its own rounds, which can exceed trainer.rounds."""
    Config().clients.do_test = True
    Config().clients.test_interval = 2
    Config().trainer.rounds = 2
    client = _build_client()
    client.configure()
    Config().algorithm.cross_silo = cross_silo
    client.current_round = 3
    client.trainer.train = Mock(return_value=1)
    client.trainer.test = Mock(return_value=0.5)
    report, _ = asyncio.run(train(client))
    assert math.isnan(report.accuracy) if cross_silo else report.accuracy == 0.5


def test_device_never_adopts_another_identity(temp_config):
    Config().server.disable_clients = True
    Config().clients.comm_simulation = True
    client = _build_client()
    assert not client.comm_simulation
    with pytest.raises(ValueError, match="identity"):
        core = client._require_composable()
        asyncio.run(core.on_payload_to_arrive({"id": 2, "current_round": 1}))
    assert client.client_id == 1


def test_reconnect_announces_device_again(temp_config, monkeypatch):
    Config().server.disable_clients = True
    Config().clients.shutdown_delay = 0
    client = _build_client()
    client._clear_checkpoint_files = Mock()
    client.sio = AsyncMock()
    events = ComposableClientEvents("/", client._require_composable())
    disconnect = events.on_disconnect

    # The shipped customized client wraps this handler.
    async def wrapped_disconnect(reason=None):
        await disconnect(reason)

    monkeypatch.setattr(events, "on_disconnect", wrapped_disconnect)

    async def scenario():
        await events.trigger_event("connect")
        await events.trigger_event("disconnect", "transport error")
        client._clear_checkpoint_files.assert_called_once()
        client.state["socket_error"] = ValueError("old transfer")
        await events.trigger_event("connect")
        assert "socket_error" not in client.state

    asyncio.run(scenario())
    assert [
        (call.args[0], call.args[1]["id"])
        for call in client.sio.emit.await_args_list
    ] == [("client_alive", 1), ("client_alive", 1)]


def test_loading_data_and_model_leaves_loop_responsive(temp_config):
    Config().server.disable_clients = True
    client = _build_client()
    client.sio = AsyncMock(sid="device")
    lifecycle = client.lifecycle_strategy

    async def scenario():
        loop = asyncio.get_running_loop()
        completed = []

        def load(*args):
            tick = Event()
            loop.call_soon_threadsafe(tick.set)
            assert tick.wait(1), "loading blocked the socket loop"
            completed.append(tick)

        lifecycle.load_data = lifecycle.configure = lifecycle.allocate_data = load
        client.training_strategy.load_payload = load
        client.training_strategy.train = AsyncMock(return_value=(Mock(), {}))
        client.communication_strategy.send_report_and_payload = AsyncMock()
        await client._require_composable().on_payload_to_arrive(
            {"id": 1, "current_round": 1, "session_id": "test"}
        )
        await client._require_composable().handle_server_payload({})
        assert len(completed) == 4

    asyncio.run(scenario())


def test_training_and_testing_leave_loop_responsive(temp_config):
    Config().clients.do_test = True
    client = _build_client()
    client.configure()

    async def scenario():
        loop = asyncio.get_running_loop()

        def work(*args):
            tick = Event()
            loop.call_soon_threadsafe(tick.set)
            assert tick.wait(1), "work blocked the socket loop"
            return 0.25

        client.trainer.train = work
        client.trainer.test = work
        report, _ = await train(client)
        assert report.accuracy == 0.25

    asyncio.run(scenario())


def test_failed_training_does_not_build_a_report(temp_config):
    client = _build_client()
    client.configure()
    client.trainer.train = Mock(side_effect=ValueError("training failed"))
    client.algorithm.extract_weights = Mock()
    with pytest.raises(ValueError, match="training failed"):
        asyncio.run(train(client))
    client.algorithm.extract_weights.assert_not_called()


def test_training_result_cannot_cross_connections(temp_config):
    Config().server.disable_clients = True
    client = _build_client()
    client.configure()
    client.sio = AsyncMock(sid="first")
    client.inbound_processor = client.outbound_processor = None
    client.communication_strategy.send_report_and_payload = AsyncMock()

    async def reconnect(context):
        context.sio.sid = "second"
        return Mock(), {}

    client.training_strategy.train = reconnect
    client.training_strategy.load_payload = Mock()
    asyncio.run(client._require_composable().handle_server_payload({}))
    client.communication_strategy.send_report_and_payload.assert_not_awaited()


def test_two_drops_discard_chunks_queued_during_training(temp_config):
    client = _build_client()
    core = client._require_composable()
    client.sio = AsyncMock(sid="first")
    events = ComposableClientEvents("/", core)
    core.on_chunk = AsyncMock()

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        async def finish(client_id):
            started.set()
            await release.wait()

        core.on_payload_done = finish
        training = asyncio.create_task(events.trigger_event("payload_done", {"id": 1}))
        await asyncio.wait_for(started.wait(), 2)
        client.sio.sid = "second"
        queued = asyncio.create_task(events.trigger_event("chunk", {"data": b"old"}))
        await asyncio.sleep(0)
        client.sio.sid = "third"
        release.set()
        await asyncio.gather(training, queued)
        await events.trigger_event("chunk", {"data": b"current"})

    asyncio.run(scenario())
    core.on_chunk.assert_awaited_once_with(b"current")


def test_test_failure_does_not_build_a_report(temp_config):
    Config().clients.do_test = True
    client = _build_client()
    client.configure()
    client.trainer.train = Mock(return_value=1)
    client.trainer.test = Mock(side_effect=ValueError("testing failed"))
    with pytest.raises(ValueError, match="testing"):
        asyncio.run(train(client))


def test_minus_one_is_a_measured_reward(temp_config, caplog):
    temp_config.clients.do_test = True
    client = _build_client()
    client.configure()
    client.trainer.testing_strategy.metric = "reward"
    client.trainer.train = Mock(return_value=1)
    client.trainer.test = Mock(return_value=-1)
    with caplog.at_level("INFO"):
        report, _ = asyncio.run(train(client))
    assert report.accuracy == -1
    assert "Test reward: -1.00" in caplog.text
    assert not {"metric", "higher_is_better", "reward"} & vars(report).keys()


def _disconnect_device(monkeypatch, reason, cleanup_error=None):
    Config().server.disable_clients = True
    Config().clients.shutdown_delay = 0
    client = _build_client()
    client._clear_checkpoint_files = Mock(side_effect=cleanup_error)
    sio = Mock(
        connected=False,
        connect=AsyncMock(),
        disconnect=AsyncMock(),
        reason=socketio.AsyncClient.reason,
    )

    async def disconnect():
        namespace = sio.register_namespace.call_args.args[0]
        await namespace.trigger_event("disconnect", reason)

    sio.wait = disconnect
    monkeypatch.setattr("socketio.AsyncClient", Mock(return_value=sio))
    asyncio.run(client.start_client())
    return sio


def test_server_disconnect_still_closes_transport(temp_config, monkeypatch):
    sio = _disconnect_device(monkeypatch, "server disconnect")
    assert not sio.connected
    sio.disconnect.assert_awaited_once_with()


@pytest.mark.parametrize(
    "reason", ["client disconnect", "server disconnect", "transport error"]
)
def test_device_exit_after_disconnect(temp_config, monkeypatch, reason):
    if reason == "transport error":
        with pytest.raises(ConnectionError, match=reason):
            _disconnect_device(monkeypatch, reason)
    else:
        _disconnect_device(monkeypatch, reason)


def test_client_disconnect_type_error_reaches_caller(temp_config, monkeypatch):
    with pytest.raises(TypeError, match="cleanup failed"):
        _disconnect_device(monkeypatch, "transport error", TypeError("cleanup failed"))


def test_device_finds_local_silo_by_registered_id(temp_config):
    Config().server.disable_clients = True
    Config().clients.total_clients = 5
    Config().clients.per_round = 2
    Config().trainer.max_concurrency = 1
    Config().algorithm.cross_silo = True
    Config().algorithm.total_silos = 2
    client = _build_client()
    client.client_id = 5
    assert client.get_edge_server_id() == 7


@pytest.mark.parametrize(
    ("use_https", "scheme"), [(None, "http"), (False, "http"), (True, "https")]
)
@pytest.mark.parametrize("cross_silo", [None, False])
def test_disabled_settings_keep_the_plain_server_address(
    temp_config, monkeypatch, use_https, scheme, cross_silo
):
    Config().server.update(address="127.0.0.1", port=8123)
    if use_https is not None:
        Config().server.use_https = use_https
    if cross_silo is not None:
        Config().algorithm.cross_silo = cross_silo
    client = _build_client()
    sio = Mock(connect=AsyncMock(), wait=AsyncMock(), disconnect=AsyncMock())
    monkeypatch.setattr("socketio.AsyncClient", Mock(return_value=sio))
    monkeypatch.setattr("asyncio.sleep", AsyncMock())

    asyncio.run(client.start_client())

    assert sio.connect.await_args.args == (f"{scheme}://127.0.0.1:8123",)
