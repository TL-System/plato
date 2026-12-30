"""Check one complete visit with independent client and server clocks."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from plato.clients import composable, simple
from plato.clients.strategies import base as client_base
from plato.clients.strategies import defaults
from plato.config import Config
from plato.servers import base, fedavg
from tests.test_utils.fakes import IdentityLifecycleStrategy


def visit(temp_config, monkeypatch, *, files, compute, skew=0, request_after=None):
    """Deliver production messages, with fixed delays between events."""
    temp_config.clients.update(
        total_clients=1,
        per_round=1,
        comm_simulation=files,
        compute_comm_time=compute,
        sleep_simulation=True,
        avg_training_time=3,
    )
    temp_config.server.update(downlink_bandwidth=8, uplink_bandwidth=4)
    temp_config.trainer.epochs = 2
    monkeypatch.setattr(Config, "client_sleep_times", [0])
    now = 0

    def advance(seconds, data=None):
        nonlocal now
        now += seconds
        return data

    def clock(offset):
        return SimpleNamespace(
            time=lambda: now + offset, perf_counter=lambda: now + offset
        )

    for module in (composable, client_base, defaults):
        monkeypatch.setattr(module, "time", clock(100))
    monkeypatch.setattr(base, "time", clock(100 + skew))

    # The serialized bytes objects are 1 and 2 MiB, including nine framing bytes.
    server = fedavg.Server()
    server.simulate_wall_time = True
    server.server_payload = lambda client_id: bytes(1024**2 - 9)
    server.inbound_processor = SimpleNamespace(process=lambda data: advance(13, data))
    emit = AsyncMock()
    server.sio = Mock(emit=emit)
    server._finish_round = AsyncMock()
    client = simple.Client(lifecycle_strategy=IdentityLifecycleStrategy())
    client.trainer = Mock(model=object(), report_train_loss=False)
    client.trainer.partition.return_value = None
    client.trainer.train.return_value = 100
    client.algorithm = Mock()
    client.algorithm.extract_weights.return_value = bytes(2 * 1024**2 - 9)
    client.inbound_processor = SimpleNamespace(process=lambda data: advance(2, data))
    client.outbound_processor = SimpleNamespace(process=lambda data: advance(3, data))
    client.sio = SimpleNamespace(sid="s", emit=AsyncMock())

    async def upload(sender):
        for message in client.sio.emit.await_args_list:
            event, data = message.args
            if event == "client_payload_done":
                advance(11)
            await getattr(sender, "on_" + event)("s", data)

    async def exchange():
        receiver = composable.ComposableClientEvents("/", client._require_composable())
        sender = base.ServerEvents("/", server)
        await server.register_client("s", 1)
        for message in emit.await_args_list:
            event, data = message.args
            if event == "payload_done":
                advance(7)
            await getattr(receiver, "on_" + event)(data)
        if request_after is not None:
            # This reply is now a round late. Ask during the second epoch.
            server.current_round = 2
            server.asynchronous_mode = server.request_update = True
            server.staleness_bound = 0
            server.wall_time += request_after
        await upload(sender)
        if request_after is not None:
            event, request = emit.await_args_list[-1].args
            assert event == "request_update"
            client.sio.emit.reset_mock()
            await receiver.on_request_update(request)
            client.trainer.obtain_model_at_time.assert_called_once_with(1, 3.5)
            await upload(sender)

    asyncio.run(exchange())
    server._finish_round.assert_awaited_once()
    return server.get_logged_items()


@pytest.mark.parametrize(
    ("files", "compute", "skew", "download", "upload"),
    [
        (True, False, 0, 0, 0),
        (True, True, 0, 1, 4),
        (False, True, 0, 1, 4),
        (False, False, 0, 7, 11),
        (False, False, 800, 7, 11),
    ],
)
def test_visit_charges_each_transfer_and_processor_once(
    temp_config, monkeypatch, files, compute, skew, download, upload
):
    row = visit(temp_config, monkeypatch, files=files, compute=compute, skew=skew)
    assert row["processing_time"] == 2 + 3
    assert row["comm_time"] == download + upload
    assert row["round_time"] == row["elapsed_time"] == download + 6 + 5 + upload


@pytest.mark.parametrize(
    ("files", "compute", "download", "upload"),
    [
        (True, False, 0, 0),
        (True, True, 1, 4),
        (False, True, 1, 4),
        (False, False, 7, 11),
    ],
)
def test_urgent_answer_keeps_the_original_download_and_inbound_processing(
    temp_config, monkeypatch, files, compute, download, upload
):
    row = visit(
        temp_config,
        monkeypatch,
        files=files,
        compute=compute,
        request_after=download + 2 + 3.5,
    )
    assert row["processing_time"] == 2 + 3
    assert row["comm_time"] == download + upload
    assert row["round_time"] == row["elapsed_time"] == download + 3.5 + 5 + upload


def test_real_clock_starts_at_training_and_includes_evaluation(
    temp_config, monkeypatch
):
    now = 10
    clock = SimpleNamespace(perf_counter=lambda: now, time=lambda: 500 - now)
    monkeypatch.setattr(base, "time", clock)
    server = fedavg.Server()
    server._send_assignment = AsyncMock()
    server._aggregate_reports = AsyncMock()
    rows = []
    server.clients_processed = lambda: rows.append(
        server.get_logged_items()["elapsed_time"]
    )

    async def evaluate():
        nonlocal now
        now += 7

    async def run():
        nonlocal now
        now = 30
        await server.register_client("a", 1)
        now = 100
        await server.register_client("b", 2)
        now += 5
        await server._process_reports()
        now += 3
        await server._process_reports()

    server._evaluate_model = evaluate
    asyncio.run(run())
    assert rows == [12, 22]
