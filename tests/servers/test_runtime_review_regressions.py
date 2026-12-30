"""Regressions for retained transfers and simulated-time worker reuse."""

import asyncio
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import socketio

from plato.clients.transport import TransportLimits
from plato.config import Config


def _server():
    from plato.servers import fedavg

    return fedavg.Server()


def _report(client_id, training_time=1, update_response=False):
    return SimpleNamespace(
        client_id=client_id,
        num_samples=1,
        accuracy=0,
        comm_time=0.0,
        training_time=training_time,
        processing_time=0,
        update_response=update_response,
    )


def _assign(server, sid, client_id):
    server.training_clients[client_id] = {
        "id": client_id,
        "starting_round": 1,
        "start_time": 0,
        "update_requested": False,
    }
    server._assign_client(sid, client_id)


async def _complete(server, sid, client_id, report=None):
    await server._client_report_arrived(
        sid, client_id, pickle.dumps(report or _report(client_id))
    )
    await server._client_chunk_arrived(sid, pickle.dumps({"w": client_id}))
    await server._client_payload_arrived(sid, client_id)
    await server._client_payload_done(sid, client_id)


def test_replies_taken_with_a_stale_client_free_slots_for_next_round(temp_config):
    async def scenario():
        server = _server()
        server.asynchronous_mode = server.simulate_wall_time = True
        server.total_clients = server.clients_per_round = 4
        server.minimum_clients = 1
        server.staleness_bound = 0
        server.current_round = 2
        server.clients = {str(i): i for i in range(1, 5)}
        server.selected_clients = [1, 2, 4]
        server.current_reported_clients = dict.fromkeys(server.selected_clients, True)
        # Client 3 is overdue. Of the replies tied with it, only 2 precedes it.
        server.reported_clients = [
            (
                finish,
                i,
                {
                    "client_id": i,
                    "starting_round": start,
                    "report": _report(i),
                    "payload": {"w": i},
                },
            )
            for finish, i, start in [(1, 1, 2), (5, 2, 2), (5, 3, 1), (5, 4, 2)]
        ]
        server._process_reports = AsyncMock()
        server.wrap_up = AsyncMock()
        server._send_assignment = AsyncMock()
        await server._process_clients(server.reported_clients[0])
        assert [item[1] for item in server.reported_clients] == [4]
        assert server.current_round == 3
        assert sorted(server.training_clients) == [1, 2, 3]

    asyncio.run(scenario())


@pytest.mark.parametrize("minimum", [3, 4])
def test_partial_urgency_preserves_heap_order(temp_config, minimum):
    async def scenario():
        server = _server()
        server.comm_simulation = False
        server.asynchronous_mode = server.simulate_wall_time = server.request_update = (
            True
        )
        server.current_round = 20
        server.wall_time = 1
        server.staleness_bound = 10
        server.minimum_clients = minimum
        finishes = [9, 20, 58, 31, 28, 94]
        server.clients = {f"s{i}": i for i in finishes}
        server.selected_clients = finishes[:]
        server.current_reported_clients = dict.fromkeys(finishes, True)
        server.reported_clients = [
            (
                i,
                i,
                {
                    "client_id": i,
                    "sid": f"s{i}",
                    "starting_round": 1 if i == 20 else 20,
                    "start_time": 0,
                    "download_time": 0,
                    "report": _report(i, i),
                    "payload": {"w": i},
                },
            )
            for i in finishes
        ]
        server.sio = SimpleNamespace(emit=AsyncMock())
        server._process_reports = AsyncMock()
        server.wrap_up = AsyncMock()
        server._select_clients = AsyncMock()
        await server._process_clients(server.reported_clients[0])
        await _complete(server, "s20", 20, _report(20, 1, True))
        assert [u.client_id for u in server.updates] == [20, 9, 28, 31][:minimum]
        assert server.wall_time == {3: 28, 4: 31}[minimum]
        server._process_reports.assert_awaited_once()

    asyncio.run(scenario())


def test_earlier_response_never_rewinds_simulated_time(temp_config):
    async def scenario():
        server = _server()
        server.comm_simulation = False
        server.asynchronous_mode = server.simulate_wall_time = True
        server.current_round = 3
        server.wall_time = 50
        server.clients = {"worker": 7}
        server.selected_clients = [7]
        server._process_reports = AsyncMock()
        server.wrap_up = AsyncMock()
        server._select_clients = AsyncMock()
        _assign(server, "worker", 7)
        await _complete(server, "worker", 7, _report(7, 2, True))
        assert server.wall_time == 50
        assert [u.client_id for u in server.updates] == [7]

    asyncio.run(scenario())


def test_batched_shared_worker_completes_every_urgent_response(temp_config):
    Config().trainer.max_concurrency = 1

    async def scenario():
        server = _server()
        server.comm_simulation = False
        server.asynchronous_mode = server.simulate_wall_time = server.request_update = (
            True
        )
        server.staleness_bound = 1
        server.minimum_clients = 1
        server.clients_per_round = 3
        server.total_clients = 10
        server.wall_time = 0
        server.clients = {"worker": 1}
        server.choose_clients = lambda pool, count: (
            [7, 2, 9] if count == 3 else [9 if 9 in pool else pool[0]]
        )
        server.sio = SimpleNamespace(emit=AsyncMock())
        server.algorithm = SimpleNamespace(extract_weights=lambda: {"w": 0})
        aggregated = []

        async def aggregate():
            aggregated.append(
                (server.current_round, [u.client_id for u in server.updates])
            )

        server._process_reports = aggregate
        server.wrap_up = AsyncMock()
        normal = []

        async def send(sid, payload, client_id):
            normal.append((server.current_round, client_id))

        server._send = send
        await server._select_clients()
        expected = [(1, 7), (1, 2), (1, 9), (2, 9), (3, 9)]
        for number, client_id in expected:
            assert normal[-1] == (number, client_id)
            duration = {7: 100, 2: 101, 9: 1}[client_id]
            await _complete(server, "worker", client_id, _report(client_id, duration))
        assert normal == expected

        def requests():
            return [
                c.args[1]["client_id"]
                for c in server.sio.emit.await_args_list
                if c.args[0] == "request_update"
            ]

        assert len(requests()) == 1
        first = requests()[0]
        assert server._session_assignments == {"worker": first}
        # The other stale report remains retained until its worker is available.
        pending = next(info for info in server.reported_clients if info[1] in (7, 2))
        assert pending[1] != first
        before = len(aggregated)
        await _complete(server, "worker", first, _report(first, 2, True))
        assert len(aggregated) == before
        assert len(requests()) == 2 and set(requests()) == {7, 2}
        second = requests()[1]
        assert server._session_assignments == {"worker": second}
        await _complete(server, "worker", second, _report(second, 2, True))
        assert server.current_round == 4
        assert {7, 2}.issubset(aggregated[-1][1])
        assert not any(c["update_requested"] for c in server.training_clients.values())
        assert len(server.training_clients) == len(server._session_assignments)

    asyncio.run(asyncio.wait_for(scenario(), 2))


def test_distinct_workers_remain_concurrent_during_urgency(temp_config):
    async def scenario():
        server = _server()
        server.comm_simulation = False
        server.asynchronous_mode = server.simulate_wall_time = server.request_update = (
            True
        )
        server.current_round = 3
        server.wall_time = 1
        server.staleness_bound = 1
        server.minimum_clients = 2
        server.clients = {
            "first": 7,
            "second": 2,
        }
        server.selected_clients = [7, 2]
        server.sio = SimpleNamespace(emit=AsyncMock())
        server._process_reports = AsyncMock()
        server.wrap_up = AsyncMock()
        server._select_clients = AsyncMock()
        for sid, client_id in [("first", 7), ("second", 2)]:
            _assign(server, sid, client_id)
            await _complete(server, sid, client_id, _report(client_id, 100))
        assert server._session_assignments == {"first": 7, "second": 2}
        await _complete(server, "first", 7, _report(7, 2, True))
        server._process_reports.assert_not_awaited()
        await _complete(server, "second", 2, _report(2, 2, True))
        server._process_reports.assert_awaited_once()
        assert not server._session_assignments
        assert {u.client_id for u in server.updates} == {7, 2}

    asyncio.run(scenario())


def test_distinct_retained_transfers_survive_worker_reuse_and_cleanup(temp_config):
    async def scenario():
        wire_size = len(pickle.dumps(_report(7))) + len(pickle.dumps({"w": 7}))
        Config().server.max_buffered_bytes = 2 * wire_size + 20
        server = _server()
        server.comm_simulation = False
        server.asynchronous_mode = True
        server.clients_per_round = 3
        server.total_clients = 10
        server.clients = {
            "first": 1,
            "second": 7,
            "third": 3,
        }
        for sid, client_id in [("first", 1), ("second", 7)]:
            _assign(server, sid, client_id)
            await _complete(server, sid, client_id)
        _assign(server, "third", 3)
        assert server._buffered_inbound_bytes() == 2 * wire_size
        server._release_processed_payloads()
        assert server._buffered_inbound_bytes() == 0
        assert server.client_payload == {}
        server.choose_clients = lambda pool, count: [7, 8]
        server.sio = socketio.AsyncServer()
        server.sio.emit = AsyncMock()
        server.algorithm = SimpleNamespace(extract_weights=lambda: {"w": 0})
        server._process_reports = AsyncMock()

        async def send(sid, payload, client_id):
            await _complete(server, sid, client_id)

        server._send = send
        await server._select_clients()
        # Both reused workers own a distinct update that waits for aggregation.
        assert server.client_payload == {"first": {"w": 7}, "second": {"w": 8}}
        assert server._buffered_inbound_bytes() == 2 * wire_size
        with pytest.raises(ValueError, match="buffered"):
            await server._client_report_arrived("third", 3, pickle.dumps(_report(3)))
        assert server._session_assignments["third"] == 3
        server.transport_limits = TransportLimits()
        await server._client_report_arrived("third", 3, pickle.dumps(_report(3)))
        with pytest.raises(ValueError, match="limit"):
            await server._client_chunk_arrived(
                "third", b"x" * (server.transport_limits.max_chunk_bytes + 1)
            )
        # Malformed ingress cleanup cannot release the queued updates.
        assert server._buffered_inbound_bytes() == 2 * wire_size
        with pytest.raises(RuntimeError, match="disconnected"):
            await server._client_disconnected("first")
        # Its unprocessed update still owns its bytes after completion cache removal.
        assert server._buffered_inbound_bytes() == 2 * wire_size
        assert server.updates[0].payload == {"w": 7}
        server._release_processed_payloads()
        assert server._buffered_inbound_bytes() == 0
        await server._close_connections()
        assert server._buffered_inbound_bytes() == 0

    asyncio.run(scenario())


def test_worker_idle_on_another_gpu_keeps_no_earlier_update(temp_config, monkeypatch):
    """Clients follow their GPU, so an even-only batch leaves one worker idle."""
    monkeypatch.setattr(Config, "gpu_count", staticmethod(lambda: 2))
    Config().trainer.max_concurrency = 1
    Config().trainer.rounds = 10

    async def scenario():
        server = _server()
        server.comm_simulation = False
        server.total_clients = 20
        server.clients = {"first": 1, "second": 2}
        server.sio = SimpleNamespace(emit=AsyncMock())
        server.algorithm = SimpleNamespace(extract_weights=lambda: {"w": 0})
        server._send = server._process_reports = server.wrap_up = AsyncMock()
        rounds = iter([[1, 2], [2, 4], [1, 2]])
        server.choose_clients = lambda pool, count: next(rounds)

        await server._select_clients()
        for sid, client_id in list(server._session_assignments.items()):
            await _complete(server, sid, client_id)
        assert server.current_round == 2
        assert len(server._session_assignments) == 1
        assert server._buffered_inbound_bytes() == 0

        ((sid, client_id),) = server._session_assignments.items()
        await _complete(server, sid, client_id)
        # The first batch waits for the second one and must survive it.
        size = server._buffered_inbound_bytes()
        assert size > 0 and [u.client_id for u in server.updates] == [client_id]
        ((sid, client_id),) = server._session_assignments.items()
        assert server._buffered_inbound_bytes() == size
        await _complete(server, sid, client_id)
        assert server.current_round == 3
        assert server._buffered_inbound_bytes() == 0

    asyncio.run(scenario())
