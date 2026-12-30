"""A silo finishes its local rounds before it hands back a model."""

import asyncio
import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from plato import client as launcher
from plato.clients import edge
from plato.processors import registry
from plato.servers import fedavg_cs
from tests.servers.test_runtime_review_regressions import _complete, _report
from tests.test_utils.fakes import FakeDatasource, FakeModel


@pytest.fixture
def silo(temp_config):
    temp_config.algorithm.update(cross_silo=True, total_silos=1, local_rounds=2)
    temp_config.args.id, temp_config.args.port = 3, 8363
    temp_config.clients.comm_simulation = False
    temp_config.server.simulate_wall_time = True
    return temp_config


def test_one_model_and_one_pair_of_processors_per_role(silo, monkeypatch):
    built = []
    create = registry.get

    def record(role, **kwargs):
        trainer = kwargs["trainer"]
        built.append((role, trainer.client_id, trainer))
        return create(role, **kwargs)

    monkeypatch.setattr(registry, "get", record)
    model = Mock(side_effect=FakeModel)
    server = fedavg_cs.Server(model=model)
    client = edge.Client(server, model=model)
    server.configure()
    launcher._prepare_client(client)

    async def assignments():
        core = client._require_composable()
        for number in (1, 2):
            await core.on_payload_to_arrive(
                {
                    "id": 3,
                    "current_round": number,
                    "current_global_round": number,
                    "session_id": "central",
                }
            )
            client.payload_strategy.teardown(client)

    asyncio.run(assignments())
    trainer = server.require_trainer()
    model.assert_called_once_with()
    assert built == [("Server", 3, trainer), ("Client", 3, trainer)]
    assert client.trainer is trainer
    assert client.algorithm is server.algorithm
    replacement = FakeModel()
    trainer.model = replacement
    assert client.trainer.context.model is client.algorithm.model is replacement


def test_edge_keeps_its_test_decision_through_setup(silo):
    silo.server.edge_do_test = False
    silo.data.testset_sampler = "label_quantity_noniid"
    source = Mock(side_effect=AssertionError("opened data"))
    server = fedavg_cs.Server(model=FakeModel, datasource=source)
    server.configure()
    silo.server.edge_do_test = True
    trainer = server.require_trainer()
    trainer.test = Mock(side_effect=AssertionError("tested"))
    asyncio.run(server._evaluate_model())
    source.assert_not_called()
    trainer.test.assert_not_called()


def test_edge_uses_the_supplied_test_set(silo):
    silo.server.edge_do_test = True
    source = FakeDatasource()
    server = fedavg_cs.Server(model=FakeModel, datasource=source)
    server.configure()
    assert server.testset is source.get_test_set()


def test_only_the_center_can_be_asynchronous(silo):
    silo.server.update(synchronous=False, minimum_edges_aggregated=1)
    local = fedavg_cs.Server(model=FakeModel)
    local.configure()
    assert not local.asynchronous_mode
    assert local.uplink_bandwidth == 50
    silo.args.id = silo.args.port = None
    central = fedavg_cs.Server(model=FakeModel)
    central.configure()
    assert central.asynchronous_mode
    assert central.uplink_bandwidth == 100


@pytest.mark.parametrize(
    "setting",
    [
        "request_update",
        "distribution_noniid",
        "label_quantity_noniid",
        "mixed_label_quantity_noniid",
        "sample_quantity_noniid",
    ],
)
def test_center_refuses_invalid_edge_requests_before_setup(silo, setting):
    silo.args.id = silo.args.port = None
    if setting == "request_update":
        silo.server.request_update = True
    else:
        silo.server.edge_do_test = True
        silo.data.testset_sampler = setting
    model = Mock(side_effect=AssertionError("built a model"))
    with pytest.raises(ValueError, match=setting):
        fedavg_cs.Server(model=model).configure()
    model.assert_not_called()


def test_unequal_silos_test_on_their_own_iid_partitions(silo):
    silo.clients.update(total_clients=3, per_round=3)
    silo.algorithm.total_silos = 2
    silo.server.edge_do_test = True
    silo.data.testset_sampler = "iid"
    source = FakeDatasource(test_length=12)
    samples = []
    for silo.args.id in (4, 5):
        server = fedavg_cs.Server(model=FakeModel, datasource=lambda: source)
        server.configure()
        assert server.testset is source.get_test_set()
        assert server.testset_sampler is not None
        samples.append(set(server.testset_sampler.get()))
    assert [len(ids) for ids in samples] == [4, 4]
    assert samples[0].isdisjoint(samples[1])


def test_edge_logs_each_finished_round_before_reset_and_signal(silo):
    silo.clients.do_test = True
    silo.params["result_types"] = "round, global_round, accuracy"
    server = fedavg_cs.Server(model=FakeModel)
    server.configure()
    server._aggregate_reports = AsyncMock()
    results = next(Path(silo.params["result_path"]).glob("*.csv"))
    signals = []

    def signal():
        signals.append(
            (
                server.current_round,
                server.current_global_round,
                len(results.read_text().splitlines()) - 1,
            )
        )

    server.model_aggregated.set = signal
    server.current_global_round = 1
    for score in (0.1, 0.2, 0.3, 0.4):
        server.current_round += 1
        report = _report(1)
        report.accuracy = score
        server.updates = [SimpleNamespace(client_id=1, report=report)]
        asyncio.run(server._process_reports())
        asyncio.run(server.wrap_up())
    assert signals == [(0, 2, 2), (0, 3, 4)]
    with results.open() as stream:
        assert list(csv.reader(stream))[1:] == [
            ["1", "1", "0.1"],
            ["2", "1", "0.2"],
            ["1", "2", "0.3"],
            ["2", "2", "0.4"],
        ]


@pytest.mark.parametrize("leaves_first", [False, True])
def test_idle_edge_releases_round_lock_and_waits_for_next_model(silo, leaves_first):
    silo.server.update(synchronous=False, disable_clients=True)
    server = fedavg_cs.Server(model=FakeModel)
    server.configure()
    send = server._send_assignment = AsyncMock()
    aggregate = server._aggregate_reports = AsyncMock()
    server.inbound_processor = None
    client = edge.Client(server)

    async def scenario():
        async def register(i):
            await server._run_round_action(server.register_client, str(i), i)

        if leaves_first:
            await register(1)
            await register(2)
            send.assert_not_called()
        server.current_global_round = 1
        turn = asyncio.create_task(client.training_strategy.train(client))
        await asyncio.sleep(0)
        if not leaves_first:
            await register(1)
            await register(2)
        assert send.await_count == 2
        await _complete(server, "1", 1)
        aggregate.assert_not_awaited()
        await server._run_round_action(server._client_disconnected, "2")
        assert server.current_round == 2
        await _complete(server, "1", 1)
        await turn
        assert not server._round_lock.locked()
        assert server.current_round == 0
        assert send.await_count == 3
        assert aggregate.await_count == 2
        assert not server.reported_clients

    asyncio.run(asyncio.wait_for(scenario(), 2))


def test_edge_with_no_clients_waits_in_the_same_local_round(silo):
    silo.server.disable_clients = True
    server = fedavg_cs.Server(model=FakeModel)
    server.configure()
    server._send_assignment = AsyncMock()
    server._aggregate_reports = AsyncMock()
    server.inbound_processor = None

    async def scenario():
        await server.register_client("a", 1)
        await server.register_client("b", 2)
        await server._client_disconnected("a")
        await server._client_disconnected("b")
        server.current_global_round = 1
        client = edge.Client(server)
        turn = asyncio.create_task(client.training_strategy.train(client))
        await asyncio.sleep(0)
        assert server._device_wait is not None
        assert not turn.done()
        await server.register_client("back", 2)
        for number in (1, 2):
            assert server.current_round == number
            await _complete(server, "back", 2)
        await turn
        assert server._device_wait is None
        assert server._aggregate_reports.await_count == 2

    asyncio.run(asyncio.wait_for(scenario(), 2))


@pytest.mark.parametrize("simulated", [False, True])
def test_edge_reports_only_the_active_turn(silo, monkeypatch, simulated):
    now = 100
    clock = SimpleNamespace(perf_counter=lambda: now, time=lambda: 0)
    monkeypatch.setattr("plato.servers.base.time", clock)
    silo.server.simulate_wall_time = simulated
    server = fedavg_cs.Server(model=FakeModel)
    server.configure()
    server._send_assignment = AsyncMock()
    server._aggregate_reports = AsyncMock()
    server.inbound_processor = None
    client = edge.Client(server)

    async def evaluate():
        nonlocal now
        now += 2

    async def turns():
        nonlocal now
        await server.register_client("a", 1)
        await server.register_client("b", 2)
        for number in (1, 2):
            server.current_global_round = number
            turn = asyncio.create_task(client.training_strategy.train(client))
            await asyncio.sleep(0)
            for _ in range(2):
                for sid in ("a", "b"):
                    client_id = server._session_assignments[sid]
                    report = _report(client_id, training_time=3)
                    report.comm_time = 0.0
                    await _complete(server, sid, client_id, report)
            result, _ = await turn
            assert result.training_time == (6 if simulated else 4)
            now += 90  # Waiting for the next global model.

    server._evaluate_model = evaluate
    asyncio.run(asyncio.wait_for(turns(), 2))
