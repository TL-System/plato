"""Registration, recovery and stopping criteria for separate devices."""

import asyncio
import gc
import pickle
import random
import threading
import weakref
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import socketio
from aiohttp import web

from plato.config import Config
from tests.servers.test_runtime_review_regressions import _complete, _report, _server


def devices():
    from plato.servers import base

    Config().server.disable_clients = True
    Config().clients.total_clients = 5
    server = _server()
    base.Server.configure(server)
    server.prng_state = random.Random(3).getstate()
    server.algorithm = SimpleNamespace(extract_weights=lambda: {"w": 0})
    server.sio = SimpleNamespace(emit=AsyncMock(), disconnect=AsyncMock())
    server._send = AsyncMock()
    server._process_reports = AsyncMock()
    server.wrap_up = AsyncMock()
    server._close = AsyncMock()
    return server, base.ServerEvents("/", server)


async def register(events, sid, client_id, pid=None):
    await events.on_client_alive(sid, {"id": client_id, "pid": pid or client_id})


def test_device_admission_and_routing_ignore_worker_limit_and_pid(temp_config):
    async def scenario():
        Config().trainer.max_concurrency = 1
        server, events = devices()
        await register(events, "second", 2, pid=1)
        assert server.current_round == 0
        await register(events, "fifth", 5, pid=1)
        assert server.current_round == 1
        assert set(server.clients_pool) == {2, 5}
        assert server._session_assignments == {"second": 2, "fifth": 5}
        assert not server.comm_simulation
        assert {call.args[0] for call in server._send.await_args_list} == {
            "second",
            "fifth",
        }
        assert (server.ping_interval, server.ping_timeout) == (25, 150)

    asyncio.run(scenario())


def test_shutdown_disconnects_device_waiting_to_register(temp_config):
    async def scenario():
        server, events = devices()
        sio = server.sio = socketio.AsyncServer()
        sio.register_namespace(events)
        sio.eio.send = AsyncMock()
        active = await sio.manager.connect("first", "/")
        await register(events, active, 2)

        async with server._round_lock:
            late = await sio.manager.connect("last", "/")
            waiting = asyncio.create_task(register(events, late, 5))
            await asyncio.sleep(0)
            assert not waiting.done()
            await server._shutdown(None)
        await waiting
        assert {call.args[0] for call in sio.eio.send.await_args_list} == {
            "first",
            "last",
        }
        assert not sio.manager.is_connected(active, "/")
        assert not sio.manager.is_connected(late, "/")
        assert not server.clients

    asyncio.run(scenario())


@pytest.mark.parametrize("device,timeout", [(False, 3600), (True, 105)])
def test_ping_defaults_and_overrides(temp_config, device, timeout):
    Config().server.disable_clients = device
    Config().server.payload_timeout = 75
    server = _server()
    assert (server.ping_interval, server.ping_timeout) == (25, timeout)
    Config().server.ping_interval = 4
    Config().server.ping_timeout = 7
    server = _server()
    assert (server.ping_interval, server.ping_timeout) == (4, 7)


@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
def test_late_upload_waits_for_server_evaluation_to_finish_the_round(temp_config, fail):
    server, events = devices()
    failure = RuntimeError("server evaluation failed")

    async def scenario():
        del server._process_reports
        server._aggregate_reports = AsyncMock()
        server.asynchronous_mode = True
        server.minimum_clients = 1
        loop = asyncio.get_running_loop()
        testing = asyncio.Event()
        release = threading.Event()

        def evaluate(testset, sampler):
            loop.call_soon_threadsafe(testing.set)
            assert release.wait(5)
            if fail:
                raise failure
            return 0.75

        server.trainer = SimpleNamespace(test=evaluate)
        await register(events, "a", 2)
        await register(events, "b", 5)
        await _complete(server, "a", 2)
        tick = asyncio.create_task(server._periodic(60))
        try:
            await asyncio.wait_for(testing.wait(), 2)
            late = asyncio.create_task(_complete(server, "b", 5))
            await asyncio.sleep(0)
            assert server.client_payload["b"] == {"w": 5}
            assert not late.done()
            assert server.current_round == 1
            assert [u.client_id for u in server.updates] == [2]
            server.wrap_up.assert_not_awaited()
        finally:
            release.set()
        try:
            await late
        finally:
            tick.cancel()
            with suppress(asyncio.CancelledError):
                await tick

    if fail:
        with pytest.raises(web.GracefulExit):
            asyncio.run(scenario())
        assert server._failure is failure
        assert server.current_round == 1
        server.wrap_up.assert_not_awaited()
    else:
        asyncio.run(scenario())
        server.wrap_up.assert_awaited_once()
        assert server.accuracy == 0.75
        assert server.current_round == 2
        assert [(u.client_id, u.staleness) for u in server.updates] == [(5, 1)]
    server._aggregate_reports.assert_awaited_once()


class Weights:
    """A payload that can be watched for collection."""


async def _upload(server, sid, client_id, training_time=1):
    """Upload one update and return a weak reference to the server's copy."""
    seen = []
    process = server._process_clients

    async def watch(info):
        seen.append(weakref.ref(info[2]["payload"]))
        await process(info)

    server._process_clients = watch
    report = pickle.dumps(_report(client_id, training_time))
    await server._client_report_arrived(sid, client_id, report)
    await server._client_chunk_arrived(sid, pickle.dumps(Weights()))
    await server._client_payload_arrived(sid, client_id)
    await server._client_payload_done(sid, client_id)
    server._process_clients = process
    return seen[0]


@pytest.mark.parametrize("filtered", [False, True])
def test_idle_devices_leave_no_update_behind(temp_config, filtered):
    async def scenario():
        server, events = devices()
        for client_id in range(1, 6):
            server.clients[f"d{client_id}"] = client_id

        async def aggregate():
            server.context.updates = server.updates
            if filtered:
                # The poisoning detector drops updates this way.
                server.updates = server.updates[:1]

        server._process_reports = aggregate
        await server._select_clients()
        for _ in range(4):
            uploads = [
                await _upload(server, sid, client_id)
                for sid, client_id in list(server._session_assignments.items())
            ]
            assert server._buffered_inbound_bytes() == 0
            assert not server.client_payload and not server.reports
            gc.collect()
            assert [upload() for upload in uploads] == [None, None]
        assert server.current_round == 5

    asyncio.run(scenario())


def test_update_waiting_for_a_later_round_is_kept(temp_config):
    async def scenario():
        server, events = devices()
        server.asynchronous_mode = server.simulate_wall_time = True
        server.staleness_bound = 10
        server.wall_time = 0
        server.clients = {"a": 2, "b": 5}
        await server._select_clients()
        slow = await _upload(server, "b", 5, training_time=1000)
        size = server._buffered_inbound_bytes()
        assert size > 0
        fast = await _upload(server, "a", 2)
        gc.collect()
        assert server.current_round == 2 and fast() is None
        assert slow() is not None and server._buffered_inbound_bytes() == size
        # A late chunk from the waiting device is refused and costs it nothing.
        with pytest.raises(ValueError, match="assignment"):
            await server._client_chunk_arrived("b", b"late")
        assert slow() is not None and server._buffered_inbound_bytes() == size

    asyncio.run(scenario())


def test_shutdown_preserves_reports_for_round_logging(temp_config):
    async def scenario():
        server, events = devices()
        server.sio = socketio.AsyncServer()
        await register(events, "a", 2)
        await register(events, "b", 5)
        await _complete(server, "a", 2)
        round_time = server.get_logged_items()["round_time"]
        await server._shutdown(None)
        assert server.get_logged_items()["round_time"] == round_time
        assert server._buffered_inbound_bytes() == 0

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "async_mode,simulate", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("report_first", [True, False])
def test_device_loss_completes_remaining_work(
    temp_config, async_mode, simulate, report_first
):
    async def scenario():
        Config().clients.comm_simulation = False
        server, events = devices()
        server.asynchronous_mode = async_mode
        server.simulate_wall_time = simulate
        server.minimum_clients = 2
        await register(events, "a", 2)
        await register(events, "b", 5)
        aggregated = []

        async def process():
            aggregated.append([u.client_id for u in server.updates])

        server._process_reports = process
        if report_first:
            await _complete(server, "a", 2)
        await events.on_disconnect("b")
        if not report_first:
            assert not aggregated
            await _complete(server, "a", 2)
        assert aggregated == [[2]]
        assert server.current_round == 2
        assert server._session_assignments == {"a": 2}
        await register(events, "back", 5)
        assert server._session_assignments == {"a": 2}
        await _complete(server, "a", 2)
        assert server._session_assignments == {"a": 2, "back": 5}

    asyncio.run(scenario())


def test_replacement_retries_an_empty_round_and_ignores_late_disconnect(temp_config):
    async def scenario():
        server, events = devices()
        server.clients_per_round = 1
        await register(events, "old", 2)
        await server._client_report_arrived("old", 2, pickle.dumps(_report(2)))

        async def disconnect(sid):
            await events.trigger_event("disconnect", sid, "server disconnect")

        server.sio.disconnect.side_effect = disconnect
        async with asyncio.timeout(2):
            await events.trigger_event("client_alive", "new", {"id": 2})
        server.sio.disconnect.assert_awaited_once_with("old")
        await disconnect("old")
        assert server.clients == {"new": 2}
        assert server._session_assignments == {"new": 2}
        assert not server._inbound_transfers
        assert server.current_round == 1
        await _complete(server, "new", 2)
        server._process_reports.assert_awaited_once()

    asyncio.run(scenario())


def test_empty_round_restarts_when_one_device_returns(temp_config):
    async def scenario():
        Config().clients.comm_simulation = False
        server, events = devices()
        await register(events, "a", 2)
        await register(events, "b", 5)
        await events.on_disconnect("a")
        await events.on_disconnect("b")
        server._process_reports.assert_not_awaited()
        await register(events, "back", 5)
        assert server._session_assignments == {"back": 5}
        assert server.current_round == 1
        await _complete(server, "back", 5)
        server._process_reports.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "kind", ["identity", "pickle", "limit", "timeout", "timing", "processor"]
)
def test_bad_upload_disconnects_only_its_sender(temp_config, kind, caplog):
    async def scenario():
        Config().clients.comm_simulation = False
        Config().server.payload_timeout = 0.05
        Config().server.max_payload_bytes = 32
        server, events = devices()
        await register(events, "a", 2)
        await register(events, "b", 5)
        server.sio.disconnect.side_effect = events.on_disconnect
        server._stop = Mock()
        claimed = 5 if kind != "identity" else 2
        report = _report(5)
        if kind == "timing":
            del report.comm_time
        failure = RuntimeError("processor failed")
        if kind == "processor":
            server.inbound_processor = Mock(process=Mock(side_effect=failure))
        await events.trigger_event(
            "client_report", "b", {"id": claimed, "report": pickle.dumps(report)}
        )
        if kind in ("timing", "processor"):
            await events.trigger_event("chunk", "b", {"data": pickle.dumps({"w": 5})})
            await events.trigger_event("client_payload", "b", {"id": 5})
            await events.trigger_event("client_payload_done", "b", {"id": 5})
        if kind == "processor":
            assert any(
                r.exc_info and r.exc_info[1] is failure and r.exc_info[2] is not None
                for r in caplog.records
            )
            server.inbound_processor = None
        if kind in ("pickle", "limit"):
            raw = b"broken" if kind == "pickle" else b"x" * 33
            await events.trigger_event("chunk", "b", {"data": raw})
            if kind == "pickle":
                await events.trigger_event("client_payload", "b", {"id": 5})
        if kind == "timeout":
            await asyncio.sleep(0.1)
        server._stop.assert_not_called()
        server.sio.disconnect.assert_awaited_once_with("b")
        assert server._session_assignments == {"a": 2}
        assert not server._inbound_transfers
        await _complete(server, "a", 2)
        server._process_reports.assert_awaited_once()

    asyncio.run(scenario())


def test_slow_s3_transfer_does_not_block_another_upload(temp_config, monkeypatch):
    async def scenario():
        server, events = devices()
        server.s3_client = Mock()
        server.sio.disconnect.side_effect = events.on_disconnect
        server._stop = Mock()
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_read(*args):
            started.set()
            await release.wait()
            raise TimeoutError

        monkeypatch.setattr("plato.servers.base.receive_s3_payload", slow_read)
        await register(events, "a", 2)
        await register(events, "b", 5)
        for sid, client_id in [("a", 2), ("b", 5)]:
            await events.trigger_event(
                "client_report",
                sid,
                {"id": client_id, "report": pickle.dumps(_report(client_id))},
            )

        download = asyncio.create_task(
            events.trigger_event(
                "client_payload_done",
                "b",
                {"id": 5, "s3_key": "client_payload_5_0_1_" + "a" * 32},
            )
        )
        try:
            async with asyncio.timeout(2):
                await started.wait()
                await events.trigger_event("chunk", "a", {"data": pickle.dumps(2)})
                await events.trigger_event("client_payload", "a", {"id": 2})
                await events.trigger_event("client_payload_done", "a", {"id": 2})
                assert [u.client_id for u in server.updates] == [2]
        finally:
            release.set()
            await download
        server._stop.assert_not_called()
        server.sio.disconnect.assert_awaited_once_with("b")
        server._process_reports.assert_awaited_once()
        assert server._session_assignments == {"a": 2}
        assert not server._inbound_transfers

    asyncio.run(scenario())


def test_async_round_never_assigns_an_occupied_worker(temp_config):
    async def scenario():
        server = _server()
        server.comm_simulation = False
        server.asynchronous_mode = True
        server.total_clients = 5
        server.clients_per_round = 3
        server.algorithm = SimpleNamespace(extract_weights=lambda: {})
        server.sio = SimpleNamespace(emit=AsyncMock())
        server._send = AsyncMock()
        server.current_round = 1
        from plato.servers import base

        events = base.ServerEvents("/", server)
        await register(events, "slow", 2)
        await register(events, "idle", 3)
        server.training_clients = {2: {"id": 2, "starting_round": 1}}
        server._assign_client("slow", 2)
        await server._select_clients()
        assert server._send.await_count == 1
        assert server._send.call_args.args[0] == "idle"
        assert server._session_assignments["slow"] == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("timeout", [0, -1, True, "bad", float("inf"), float("nan")])
def test_device_wait_must_be_bounded(temp_config, timeout):
    Config().server.device_wait_timeout = timeout
    with pytest.raises(ValueError, match="device_wait_timeout"):
        devices()


def test_empty_round_waits_without_selecting_from_an_empty_pool(temp_config):
    async def scenario():
        server, events = devices()
        await register(events, "a", 2)
        await register(events, "b", 5)
        server.choose_clients = Mock()
        await events.on_disconnect("a")
        await events.on_disconnect("b")
        server.choose_clients.assert_not_called()
        assert server._device_wait is not None

    asyncio.run(scenario())


def test_aggregation_type_error_on_last_disconnect_reaches_caller(temp_config):
    async def scenario():
        server, events = devices()
        await register(events, "a", 2)
        await register(events, "b", 5)
        await _complete(server, "a", 2)
        failure = TypeError("aggregation failed")
        server._process_reports.side_effect = failure
        server._stop = Mock()
        await events.trigger_event("disconnect", "b", "transport error")
        server._stop.assert_called_once_with(failure)

    asyncio.run(scenario())
