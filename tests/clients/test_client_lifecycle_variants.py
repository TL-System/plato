"""
Lifecycle-oriented tests covering base, composable and split-learning clients.
"""

from __future__ import annotations

import asyncio
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from plato.callbacks.client import LogProgressCallback
from plato.clients import base, edge, fedavg_personalized, split_learning
from plato.clients.strategies import DefaultCommunicationStrategy
from plato.config import Config
from tests.test_utils.fakes import (
    IdentityLifecycleStrategy,
    InMemoryReportingStrategy,
    NoOpCommunicationStrategy,
    RecordingPayloadStrategy,
    StaticTrainingStrategy,
    train,
)


class DummyClient(base.Client):
    """Concrete client wiring fake strategies for deterministic unit tests."""

    def __init__(
        self,
        *,
        model_factory,
        lifecycle_strategy,
        payload_strategy,
        training_strategy,
        reporting_strategy,
        communication_strategy,
    ):
        super().__init__(callbacks=None)

        self.custom_model = model_factory()
        self.custom_datasource = lifecycle_strategy._datasource_factory

        self.configure_strategies(
            lifecycle_strategy=lifecycle_strategy,
            payload_strategy=payload_strategy,
            training_strategy=training_strategy,
            reporting_strategy=reporting_strategy,
            communication_strategy=communication_strategy,
        )


class RecordingClientCallback(LogProgressCallback):
    """Callback capturing outbound readiness events for ordering assertions."""

    def __init__(self):
        self.events: list[str] = []

    def on_outbound_ready(self, client, report, outbound_processor):
        client.state.setdefault("event_log", []).append("callback_outbound")
        self.events.append("callback_outbound")


@pytest.fixture
def dummy_client(
    temp_config,
    fake_model_cls,
    fake_datasource_cls,
    fake_reporting_strategy,
    fake_communication_strategy,
):
    """Build a dummy client with reusable fake strategies."""
    lifecycle = IdentityLifecycleStrategy(datasource_factory=fake_datasource_cls)
    payload_strategy = RecordingPayloadStrategy()
    training_strategy = StaticTrainingStrategy()
    client = DummyClient(
        model_factory=fake_model_cls,
        lifecycle_strategy=lifecycle,
        payload_strategy=payload_strategy,
        training_strategy=training_strategy,
        reporting_strategy=fake_reporting_strategy,
        communication_strategy=fake_communication_strategy,
    )
    return client, payload_strategy, training_strategy


def test_simulated_server_payload_limit_precedes_deserialization(
    dummy_client, tmp_path, monkeypatch
):
    from plato.clients import transport

    client, _, _ = dummy_client
    Config().server.max_payload_bytes = 32
    payload = tmp_path / "oversized.pkl"
    payload.write_bytes(b"x" * 33)
    monkeypatch.setattr(
        transport, "load_pickle", lambda data: pytest.fail("parsed oversized file")
    )
    with pytest.raises(ValueError, match="Simulated server payload exceeds byte limit"):
        asyncio.run(client._require_composable().on_payload_to_arrive({
            "id": client.client_id, "current_round": 1, "session_id": "test",
            "payload_filename": str(payload),
        }))
    assert client.server_payload is None


def test_base_client_lifecycle_sets_attributes(
    dummy_client,
):
    client, payload_strategy, _ = dummy_client

    client.lifecycle_strategy.load_data(client)
    client.configure()
    client.lifecycle_strategy.allocate_data(client)

    assert client.datasource is not None
    assert client.trainset is not None
    assert client.datasource.num_train_examples() == len(client.trainset)

    inbound_payload = {"server": torch.ones(1)}
    client.training_strategy.load_payload(client, inbound_payload)
    assert client.state["loaded_payload"] == inbound_payload

    report, payload = asyncio.run(train(client))
    assert report.client_id == client.client_id
    assert report.num_samples == len(client.trainset)
    assert isinstance(payload, dict)
    assert set(payload.keys()) == {"weights"}
    assert payload_strategy.events == []  # no payload handling path yet


def test_composable_client_handles_payload_roundtrip(
    temp_config,
    tmp_path,
    fake_model_cls,
    fake_datasource_cls,
    fake_reporting_strategy,
    fake_communication_strategy,
):
    payload_strategy = RecordingPayloadStrategy()
    client = DummyClient(
        model_factory=fake_model_cls,
        lifecycle_strategy=IdentityLifecycleStrategy(
            datasource_factory=fake_datasource_cls
        ),
        payload_strategy=payload_strategy,
        training_strategy=StaticTrainingStrategy(),
        reporting_strategy=fake_reporting_strategy,
        communication_strategy=fake_communication_strategy,
    )

    client.lifecycle_strategy.load_data(client)
    client.configure()
    client.lifecycle_strategy.allocate_data(client)

    payload_data = {"weights": torch.tensor([3.0])}
    payload_path = tmp_path / "payload.pkl"
    with payload_path.open("wb") as handle:
        pickle.dump(payload_data, handle)

    response = {
        "current_round": 3,
        "id": client.client_id,
        "session_id": "test",
        "payload_filename": str(payload_path),
    }

    asyncio.run(client._require_composable().on_payload_to_arrive(response))

    assert client.current_round == 3
    assert client.server_payload == payload_data
    assert "handle_done" in payload_strategy.events
    assert client.state["sent_reports"]
    assert client.state["sent_payloads"]


def test_base_client_handles_missing_datasource(
    temp_config,
    fake_model_cls,
    fake_reporting_strategy,
    fake_communication_strategy,
):
    payload_strategy = RecordingPayloadStrategy()
    client = DummyClient(
        model_factory=fake_model_cls,
        lifecycle_strategy=IdentityLifecycleStrategy(datasource_factory=None),
        payload_strategy=payload_strategy,
        training_strategy=StaticTrainingStrategy(),
        reporting_strategy=fake_reporting_strategy,
        communication_strategy=fake_communication_strategy,
    )

    client.lifecycle_strategy.load_data(client)
    client.lifecycle_strategy.allocate_data(client)
    client.state["event_log"] = []

    client.training_strategy.load_payload(client, {"dummy": 1})
    report, _ = asyncio.run(train(client))

    assert report.num_samples == 0
    assert client.datasource is None
    assert client.trainset is None


def test_composable_client_request_update_orders_callbacks(dummy_client):
    client, payload_strategy, _ = dummy_client

    client.lifecycle_strategy.load_data(client)
    client.configure()
    client.lifecycle_strategy.allocate_data(client)
    client.training_strategy.load_payload(client, {"initial": 1})
    asyncio.run(train(client))

    recording_callback = RecordingClientCallback
    client.add_callbacks([recording_callback])
    callback_instance = next(
        cb
        for cb in client.callback_handler.callbacks
        if isinstance(cb, RecordingClientCallback)
    )

    client.state["event_log"] = []
    client.state["visits"] = {client.client_id: (1, 0.0, 0.0)}
    client.trainer = SimpleNamespace(obtain_model_at_time=lambda *_: None)
    payload_strategy.events.clear()

    request = {"client_id": client.client_id, "time": 0.5}
    asyncio.run(client._require_composable().on_request_update(request))

    assert client.state["event_log"] == [
        "payload_outbound",
        "callback_outbound",
    ]
    assert callback_instance.events == ["callback_outbound"]
    assert payload_strategy.events.count("outbound_ready") == 1
    assert client.state["sent_reports"]
    assert client.state["sent_payloads"]


def test_composable_client_chunk_flow_supports_retries(dummy_client):
    client, payload_strategy, _ = dummy_client

    client.comm_simulation = False

    core = client._require_composable()
    payload_bytes = pickle.dumps({"weights": torch.tensor([1.0])})

    asyncio.run(core.on_chunk(payload_bytes))
    asyncio.run(core.on_payload_arrived(client.client_id))
    asyncio.run(core.on_payload_done(client.client_id))

    assert "chunk" in payload_strategy.events
    assert "commit" in payload_strategy.events
    assert "finalise" in payload_strategy.events
    assert "handle_done" in payload_strategy.events
    assert client.state["sent_reports"]
    assert client.state["sent_payloads"]

    # Second run should not raise and should reuse buffers cleanly.
    payload_strategy.events.clear()
    asyncio.run(core.on_chunk(payload_bytes))
    asyncio.run(core.on_payload_arrived(client.client_id))
    asyncio.run(core.on_payload_done(client.client_id))
    assert "handle_done" in payload_strategy.events


def test_specialized_clients_set_up_shared_defaults_once(temp_config, monkeypatch):
    Config().clients.do_test = False
    calls = []
    monkeypatch.setattr(
        DefaultCommunicationStrategy, "setup", lambda self, context: calls.append(self)
    )
    clients = (
        edge.Client(server=object()),
        fedavg_personalized.Client(),
        split_learning.Client(),
    )
    assert calls == [client.communication_strategy for client in clients]


def test_edge_client_customizes_its_report_once(temp_config):
    class Client(edge.Client):
        def customize_report(self, report):
            report.edges = getattr(report, "edges", 0) + 1
            return report

    server = Mock(comm_overhead=0, total_samples=4)
    server.run_global_round = AsyncMock(return_value=2.0)
    report, _ = asyncio.run(train(Client(server)))
    assert report.edges == 1


def test_split_learning_defaults_to_no_local_testing(temp_config):
    del Config().clients["do_test"]
    client = split_learning.Client()
    state = client.state["split_learning"]
    assert state["iterations"] == state["iter_left"] == 1


def test_split_learning_client_state_management(temp_config):
    original_clients = Config.clients
    clients_dict = dict(original_clients._asdict())
    clients_dict["iteration"] = 5
    clients_dict["do_test"] = False
    new_clients = Config.node_from_dict(clients_dict)
    Config.clients = new_clients
    instance = getattr(Config, "_instance", None)
    if instance is not None:
        instance.clients = new_clients

    try:
        client = split_learning.Client()
        state = client.state["split_learning"]

        assert state["iterations"] == 5
        assert state["iter_left"] == 5
    finally:
        Config.clients = original_clients
        instance = getattr(Config, "_instance", None)
        if instance is not None:
            instance.clients = original_clients
