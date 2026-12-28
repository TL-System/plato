"""End-to-end smoke tests for the strategy-based client runtime."""

import asyncio
import math
from dataclasses import dataclass
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from torch.utils.data import Dataset

from plato.algorithms import fedavg
from plato.clients import simple
from plato.clients.composable import ComposableClientEvents
from plato.config import Config
from plato.trainers.composable import ComposableTrainer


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


def _build_client():
    """Instantiate a client wired with custom model, datasource, and trainer."""
    return simple.Client(
        model=torch.nn.Linear(4, 2),
        datasource=ToyDatasource,
        trainer=ComposableTrainer,
        algorithm=lambda trainer: fedavg.Algorithm(trainer),
    )


def test_simple_client_trains_with_default_strategies(temp_config):
    """A simple client should complete one training round using the strategy stack."""
    Config().trainer = Config().trainer._replace(epochs=1, batch_size=2)

    client = _build_client()

    # Assign identifiers expected by the client runtime.
    client.client_id = 1
    client._context.client_id = 1
    client.current_round = 1
    client._context.current_round = 1

    # Prepare data and runtime components.
    client._load_data()
    client.configure()
    client._allocate_data()

    report, payload = asyncio.run(client._train())

    assert report.client_id == 1
    # With partition_size=4 each client receives four samples.
    assert report.num_samples == 4
    assert math.isnan(report.accuracy)
    assert isinstance(payload, dict)
    assert all(isinstance(value, torch.Tensor) for value in payload.values())


def test_skipped_test_does_not_report_zero(temp_config):
    Config().clients.do_test = True
    Config().clients.test_interval = 2
    client = _build_client()
    client.configure()
    client._context.current_round = 1
    client.trainer.train = Mock(return_value=1)
    report, _ = asyncio.run(client._train())
    assert math.isnan(report.accuracy)


def test_device_never_adopts_another_identity(temp_config):
    Config().server.disable_clients = True
    Config().clients.comm_simulation = True
    client = _build_client()
    assert not client.comm_simulation
    with pytest.raises(ValueError, match="identity"):
        asyncio.run(client._payload_to_arrive({"id": 2, "current_round": 1}))
    assert client.client_id == 1


def test_reconnect_announces_device_again(temp_config, monkeypatch):
    Config().server.disable_clients = True
    Config().clients.shutdown_delay = 0
    client = _build_client()
    client._clear_checkpoint_files = Mock()
    client._context.sio = AsyncMock()
    events = ComposableClientEvents("/", client._require_composable())
    disconnect = events.on_disconnect

    # The shipped customized client overrides disconnect without a reason.
    async def legacy_disconnect():
        await disconnect()

    monkeypatch.setattr(events, "on_disconnect", legacy_disconnect)

    async def scenario():
        await events.trigger_event("connect")
        await events.trigger_event("disconnect", "transport error")
        client._clear_checkpoint_files.assert_called_once()
        await events.trigger_event("connect")

    asyncio.run(scenario())
    assert [
        (call.args[0], call.args[1]["id"])
        for call in client._context.sio.emit.await_args_list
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
        await client._payload_to_arrive({"id": 1, "current_round": 1})
        await client._handle_payload({})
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
        report, _ = await client._train()
        assert report.accuracy == 0.25

    asyncio.run(scenario())


def test_failed_training_does_not_build_a_report(temp_config):
    client = _build_client()
    client.configure()
    client.trainer.train = Mock(side_effect=ValueError("training failed"))
    client.algorithm.extract_weights = Mock()
    with pytest.raises(ValueError, match="training failed"):
        asyncio.run(client._train())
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
    asyncio.run(client._handle_payload({}))
    client.communication_strategy.send_report_and_payload.assert_not_awaited()


def test_test_failure_does_not_build_a_report(temp_config):
    Config().clients.do_test = True
    client = _build_client()
    client.configure()
    client.trainer.train = Mock(return_value=1)
    client.trainer.test = Mock(return_value=-1)
    with pytest.raises(ValueError, match="testing"):
        asyncio.run(client._train())


def test_client_disconnect_type_error_reaches_caller(temp_config, monkeypatch):
    Config().server.disable_clients = True
    Config().clients.shutdown_delay = 0
    client = _build_client()
    client._clear_checkpoint_files = Mock(side_effect=TypeError("cleanup failed"))
    sio = Mock(connected=False, connect=AsyncMock())

    async def disconnect():
        namespace = sio.register_namespace.call_args.args[0]
        await namespace.trigger_event("disconnect", "transport error")

    sio.wait = disconnect
    monkeypatch.setattr("socketio.AsyncClient", Mock(return_value=sio))
    with pytest.raises(TypeError, match="cleanup failed"):
        asyncio.run(client.start_client())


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
