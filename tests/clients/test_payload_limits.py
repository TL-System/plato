"""The default inbound client pipeline bounds incomplete/malformed transfers."""

import asyncio
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.defaults import DefaultPayloadStrategy
from plato.clients.transport import InboundTransfer, TransportLimits
from plato.config import Config, TomlConfigLoader
from tests.integration.utils import configure_environment

ROOT = Path(__file__).resolve().parents[2]
MIB = 1024**2


@pytest.mark.parametrize(
    "kind", ["valid", "oversize", "malformed", "incomplete", "wrong_id", "timeout"]
)
def test_default_client_payload_cleanup_and_retry(temp_config, kind):
    Config().server.max_chunk_bytes = 64
    Config().server.payload_timeout = 0.03

    async def scenario():
        context = ClientContext()
        context.client_id = 7
        context.comm_simulation = False
        context.owner = SimpleNamespace(chunks=[], server_payload=None)
        strategy = DefaultPayloadStrategy()
        strategy.reset_payload(context)
        if kind == "valid":
            await strategy.accumulate_chunk(context, pickle.dumps({"w": 1}))
            await strategy.commit_chunk_group(context, 7)
            assert await strategy.finalise_inbound_payload(context, 7) == {"w": 1}
        elif kind == "timeout":
            await strategy.accumulate_chunk(context, b"x")
            await asyncio.sleep(0.06)
            assert context.server_payload is None
            assert context.owner.chunks == []
        else:
            with pytest.raises((ValueError, pickle.UnpicklingError)):
                if kind == "oversize":
                    await strategy.accumulate_chunk(context, b"x" * 65)
                elif kind == "malformed":
                    await strategy.accumulate_chunk(context, b"broken")
                    await strategy.commit_chunk_group(context, 7)
                else:
                    await strategy.accumulate_chunk(context, pickle.dumps({"w": 1}))
                    await strategy.finalise_inbound_payload(
                        context, 2 if kind == "wrong_id" else 7
                    )
            assert context.chunks == []
            assert context.server_payload is None
        # A failed transfer must leave the next valid round usable.
        strategy.reset_payload(context)
        await strategy.accumulate_chunk(context, pickle.dumps({"w": 2}))
        await strategy.commit_chunk_group(context, 7)
        assert await strategy.finalise_inbound_payload(context, 7) == {"w": 2}
        assert context.chunks == []

    asyncio.run(scenario())


def test_incomplete_server_transfer_breaks_socket_wait(temp_config):
    from unittest.mock import AsyncMock

    Config().server.payload_timeout = 0.02

    async def scenario():
        context = ClientContext()
        context.comm_simulation = False
        context.sio = AsyncMock()
        strategy = DefaultPayloadStrategy()
        strategy.reset_payload(context)
        await strategy.accumulate_chunk(context, b"x")
        await asyncio.sleep(0.05)
        context.sio.disconnect.assert_awaited_once()
        assert isinstance(context.state.get("socket_error"), TimeoutError)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "per_round,settings,expected",
    [
        (1, {}, 1024 * MIB),
        (26, {}, 26 * 513 * MIB),
        (4, {"max_payload_bytes": 640 * MIB, "max_report_bytes": MIB}, 2564 * MIB),
        (26, {"max_buffered_bytes": 100}, 100),
        # Real-time asynchronous servers reassign every idle worker after a round.
        (26, {"synchronous": False}, 26 * 513 * MIB),
        (26, {"synchronous": False, "simulate_wall_time": True}, 52 * 513 * MIB),
    ],
)
def test_update_buffer_default(temp_config, per_round, settings, expected):
    Config().clients.per_round = per_round
    Config().server.update(settings)
    assert TransportLimits.from_config().max_buffered_bytes == expected


@pytest.mark.parametrize("port,updates", [(None, 3), (8001, 4)])
def test_cross_silo_buffer_counts_only_own_updates(temp_config, port, updates):
    """Three silos share ten clients, at most four each."""
    Config().clients.per_round = 10
    Config().algorithm.update(cross_silo=True, total_silos=3)
    Config.args.port = port
    assert TransportLimits.from_config().max_buffered_bytes == updates * 513 * MIB


def _admit_largest_updates(server):
    """Reserve the largest allowed update from every client of one round."""
    limits = server.transport_limits

    async def scenario():
        for client_id in range(1, server.clients_per_round + 1):
            sid = str(client_id)
            server.clients[sid] = client_id
            server.training_clients[client_id] = {}
            server._assign_client(sid, client_id)
            transfer = InboundTransfer(limits, lambda: None)
            transfer.report_bytes = limits.max_report_bytes
            server._inbound_transfers[sid] = transfer
            # Only counts bytes, so no memory is needed.
            server._reserve_inbound_bytes(sid, limits.max_payload_bytes)
        for sid in list(server.clients):
            server._clear_inbound_transfer(sid)

    asyncio.run(scenario())


def test_shipped_configs_admit_the_largest_update_from_each_client():
    from plato.servers import fedavg, fedavg_cs

    checked = 0
    for folder in ("configs", "examples"):
        for path in sorted((ROOT / folder).rglob("*.toml")):
            settings = TomlConfigLoader(path).load()
            if "per_round" not in settings.get("clients", {}):
                continue  # an included fragment or a package definition
            checked += 1
            with configure_environment(settings) as config:
                if not getattr(config.algorithm, "cross_silo", False):
                    _admit_largest_updates(fedavg.Server())
                    continue
                _admit_largest_updates(fedavg_cs.Server())
                Config.args.port = 8001
                for silo in range(1, config.algorithm.total_silos + 1):
                    Config.args.id = config.clients.total_clients + silo
                    _admit_largest_updates(fedavg_cs.Server())
    assert checked > 50


def test_simulated_async_run_fits_the_default_buffer(temp_config):
    """Idle workers keep their last update after its aggregation."""
    from tests.servers.test_runtime_review_regressions import _report, _server

    Config().clients.update(per_round=4, total_clients=20)
    Config().server.update(synchronous=False, simulate_wall_time=True)
    Config().trainer.rounds = 100

    async def scenario():
        server = _server()
        server.comm_simulation = False
        server.total_clients = 20
        server.asynchronous_mode = server.simulate_wall_time = True
        server.clients = {f"worker{i}": i for i in range(1, 5)}
        server.algorithm = SimpleNamespace(extract_weights=lambda: {"w": 0})
        server.sio = SimpleNamespace(emit=AsyncMock())
        server._send = server._process_reports = server.wrap_up = AsyncMock()
        await server._select_clients()
        for step in range(40):
            sid, client_id = list(server._session_assignments.items())[-1]
            # Later updates finish earlier, so the first ones stay queued.
            report = pickle.dumps(_report(client_id, 50 - step))
            await server._client_report_arrived(sid, client_id, report)
            raw = pickle.dumps({"w": client_id})
            await server._client_chunk_arrived(sid, raw)
            server._reserve_inbound_bytes(
                sid, server.transport_limits.max_payload_bytes - len(raw)
            )
            await server._client_payload_arrived(sid, client_id)
            await server._client_payload_done(sid, client_id)
        assert server.current_round > 30

    asyncio.run(scenario())
