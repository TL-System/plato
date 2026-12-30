"""Client and server lifetimes over real loopback sockets."""

import asyncio
import os
import subprocess
import sys
import time
import tomllib
from contextlib import asynccontextmanager

import pytest
import socketio

from plato.utils import toml_writer
from tests.integration.startup_harness import REPO, available_port, run_probe
from tests.integration.utils import build_minimal_config

pytestmark = [pytest.mark.integration, pytest.mark.runtime]


@pytest.fixture
def peers(tmp_path):
    port = available_port()
    config = build_minimal_config(rounds=4, clients_per_round=2, total_clients=5)
    config["server"].update(
        port=port,
        disable_clients=True,
        do_test=False,
        ping_interval=1,
        device_wait_timeout=0.5,
    )
    config["clients"]["shutdown_delay"] = 0
    config["data"]["sampler"] = "all_inclusive"
    config["trainer"]["target_accuracy"] = 0  # A skipped test cannot end the run.
    toml_writer.dump(config, tmp_path / "client.toml")
    config["clients"]["enable_reconnect"] = True
    toml_writer.dump(config, tmp_path / "reconnect.toml")
    config["trainer"]["max_concurrency"] = 1
    toml_writer.dump(config, tmp_path / "server.toml")
    processes = []

    def start(name, client_id=None, *, via=port, reconnect=False):
        log = tmp_path / f"{name}.log"
        args = ["-c", "server.toml"]
        if client_id is not None:
            args[1] = "reconnect.toml" if reconnect else "client.toml"
            args.extend(["-i", str(client_id), "-s", f"127.0.0.1:{via}"])
        env = {**os.environ, "PYTHONPATH": str(REPO)}
        env.pop("config_file", None)
        with log.open("w") as output:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "tests.integration.runtime_device",
                    "--cpu",
                    "-b",
                    name,
                    *args,
                ],
                cwd=tmp_path,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        processes.append(proc)
        return proc, log

    try:
        yield start, port
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)


def wait_for(peer, message, count=1):
    proc, log = peer
    deadline = time.monotonic() + 30
    while log.read_text().count(message) < count:
        assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
        time.sleep(0.02)


@asynccontextmanager
async def device_link(port, *, delay=0, hold=None):
    """Delay a download or withhold the device's TCP close from the server."""
    delayed = False
    devices = []

    async def copy(reader, writer, pause=0, before_close=None):
        nonlocal delayed
        try:
            while data := await reader.read(65536):
                if pause and len(data) > 4096:
                    await asyncio.sleep(pause)
                    delayed = True
                    pause = 0
                writer.write(data)
                await writer.drain()
        except ConnectionError:
            pass
        if before_close is not None:
            await before_close.wait()
        writer.close()

    async def relay(reader, writer):
        source, target = await asyncio.open_connection("127.0.0.1", port)
        devices.append(writer)
        await asyncio.gather(
            copy(reader, target, before_close=hold), copy(source, writer, delay)
        )

    async with await asyncio.start_server(relay, "127.0.0.1", 0) as proxy:
        yield proxy.sockets[0].getsockname()[1], devices
        assert not delay or delayed


def test_slow_model_transfer_within_payload_timeout(peers):
    start, port = peers
    server = start("server")
    wait_for(server, "Running on")

    async def scenario():
        # The former ping window is 1 + 2 seconds in this harness.
        async with device_link(port, delay=5) as (via, _):
            slow = start("slow", 2, via=via)
            other = start("other", 4)
            for proc, log in [slow, other, server]:
                assert await asyncio.to_thread(proc.wait, 40) == 0, log.read_text()
            assert "round 4 received [(2, 2), (4, 4)]" in server[1].read_text()

    asyncio.run(scenario())


def test_server_evaluation_outlasts_ping_window_without_losing_devices(peers, tmp_path):
    start, _ = peers
    config = tomllib.loads((tmp_path / "client.toml").read_text())
    # The harness scales the timeout to 2 s. Each server test takes at least 5 s.
    config["server"].update(do_test=True, ping_timeout=20)
    config["trainer"]["rounds"] = 2
    del config["trainer"]["target_accuracy"]
    toml_writer.dump(config, tmp_path / "server.toml")
    server = start("server")
    wait_for(server, "Running on")
    devices = [start("first", 2), start("second", 4)]
    for proc, log in [*devices, server]:
        assert proc.wait(timeout=40) == 0, log.read_text()
    output = server[1].read_text()
    assert output.count("Global model accuracy") == 2
    for number in (1, 2):
        assert output.count(f"round {number} received [(2, 2), (4, 4)]") == 1


def test_devices_keep_partitions_through_loss_and_return(peers, tmp_path):
    for client_id, number in [(4, 2), (2, 2), (2, 3)]:
        (tmp_path / f"pause-{client_id}-{number}").touch()
    start, _ = peers
    server = start("server")
    wait_for(server, "Running on")
    first = start("first", 2)
    wait_for(server, "New client with id #2 arrived")
    second = start("second", 4)
    wait_for(second, "training 4 2 4")
    wait_for(first, "training 2 2 2")
    second[0].kill()
    second[0].wait(timeout=5)
    wait_for(server, "disconnected")
    (tmp_path / "pause-2-2").unlink()
    wait_for(first, "training 2 3 2")
    back = start("back", 4)
    wait_for(server, "New client with id #4 arrived", count=2)
    (tmp_path / "pause-2-3").unlink()

    for proc, log in [server, first, back]:
        assert proc.wait(timeout=15) == 0, log.read_text()
    rounds = [
        line for line in server[1].read_text().splitlines() if line.startswith("round ")
    ]
    assert rounds == [
        "round 1 received [(2, 2), (4, 4)]",
        "round 2 received [(2, 2)]",
        "round 3 received [(2, 2)]",
        "round 4 received [(2, 2), (4, 4)]",
    ]
    assert "training 4 4 4" in back[1].read_text()
    assert not list(tmp_path.glob("*/checkpoints/lenet5/lenet5*.pkl"))


@pytest.mark.parametrize("restart", [False, True], ids=["reconnect", "restart"])
def test_device_replaces_half_open_connection(peers, tmp_path, restart):
    start, port = peers
    server = start("server")
    wait_for(server, "Running on")
    first, second = tmp_path / "pause-2-1", tmp_path / "pause-4-1"
    first.touch()
    second.touch()

    async def scenario():
        release = asyncio.Event()
        async with device_link(port, hold=release) as (via, connections):
            device = start("device", 2, via=via, reconnect=not restart)
            other = start("other", 4)
            await asyncio.to_thread(wait_for, device, "training 2 1 2")
            if restart:
                device[0].kill()
                device[0].wait(timeout=5)
                device = start("back", 2)
            else:
                for connection in connections:
                    connection.transport.abort()
            await asyncio.to_thread(wait_for, server, "replaced by a newer connection")
            release.set()
            assert server[1].read_text().count("New client with id #2 arrived") == 2
            first.unlink()
            second.unlink()
            for proc, log in [device, other, server]:
                assert await asyncio.to_thread(proc.wait, 15) == 0, log.read_text()
            assert "round 1 received [(4, 4)]" in server[1].read_text()
            assert "round 2 received [(2, 2), (4, 4)]" in server[1].read_text()

    asyncio.run(scenario())


def test_two_drops_during_training_skip_the_disconnected_round(peers, tmp_path):
    start, port = peers
    server = start("server")
    wait_for(server, "Running on")
    for gate in ("pause-2-1", "pause-4-1", "pause-4-2"):
        (tmp_path / gate).touch()

    async def scenario():
        async with device_link(port) as (via, connections):
            device = start("device", 2, via=via, reconnect=True)
            other = start("other", 4)
            await asyncio.to_thread(wait_for, device, "training 2 1 2")
            for number in (1, 2):
                await asyncio.to_thread(wait_for, other, f"training 4 {number} 4")
                for connection in connections:
                    connection.transport.abort()
                await asyncio.to_thread(
                    wait_for, server, "New client with id #2 arrived", number + 1
                )
                (tmp_path / f"pause-4-{number}").unlink()
            await asyncio.to_thread(wait_for, other, "training 4 3 4")
            (tmp_path / "pause-2-1").unlink()
            for proc, log in [device, other, server]:
                assert await asyncio.to_thread(proc.wait, 15) == 0, log.read_text()
            assert "training 2 2 2" not in device[1].read_text()
            assert "training 2 3 2" in device[1].read_text()
            assert "round 3 received [(2, 2), (4, 4)]" in server[1].read_text()

    asyncio.run(scenario())


def test_newest_device_keeps_the_id_and_out_of_range_is_refused(peers):
    start, _ = peers
    server = start("server")
    wait_for(server, "Running on")
    original = start("original", 2, reconnect=True)
    wait_for(server, "New client with id #2 arrived")
    duplicate = start("duplicate", 2)
    invalid = start("invalid", 6)
    replaced = "replaced by a newer connection with the same client id"
    for (proc, log), reason in [(original, replaced), (invalid, "1 to 5")]:
        assert proc.wait(timeout=30) > 0, log.read_text()
        assert reason in log.read_text()
    assert original[1].read_text().count("Connected to the server") == 1
    other = start("other", 4)
    for proc, log in [duplicate, other, server]:
        assert proc.wait(timeout=30) == 0, log.read_text()
    assert "training 2 4 2" in duplicate[1].read_text()


def test_losing_all_devices_expires_an_empty_round(peers):
    start, port = peers
    server = start("server")
    wait_for(server, "Running on")

    async def lose_both():
        clients = [socketio.AsyncClient(reconnection=False) for _ in range(2)]
        selected = asyncio.Event()
        try:
            for i, client in enumerate(clients, 1):
                client.on("payload_to_arrive", lambda data: selected.set())
                await client.connect(f"http://127.0.0.1:{port}")
                await client.emit("client_alive", {"pid": i, "id": i})
            await asyncio.wait_for(selected.wait(), 5)
        finally:
            for client in clients:
                await client.disconnect()

    asyncio.run(lose_both())
    assert server[0].wait(timeout=5) > 0, server[1].read_text()
    assert "Timed out waiting for a device" in server[1].read_text()


@pytest.mark.parametrize(
    "case,reason",
    [("socket_handler", "aggregation failed"), ("socket_crash", "disconnected")],
)
def test_simulation_failure_reaches_caller(tmp_path, case, reason):
    result = run_probe(tmp_path / case, case, timeout=90)
    assert not result["timed_out"] and not result["forced"], result
    assert not result["survivors"], result
    assert result["returncode"] > 0, result
    assert "Traceback" in result["stderr"] and reason in result["stderr"], result
    assert any(
        e["event"] == "caller_error" and reason in e["message"]
        for e in result["events"]
    ), result


@pytest.mark.slow
def test_private_retry_reports_the_budget_after_worker_disconnect(tmp_path):
    """Client 2 saves its spend and crashes just before sending its update."""
    result = run_probe(tmp_path / "retry", "socket_crash", private=True, timeout=120)
    assert not result["timed_out"] and not result["forced"], result
    assert not result["survivors"] and result["returncode"] > 0, result
    assert sum(
        e["event"] == "client_trained" and e["client_id"] == 2
        for e in result["events"]
    ) == 1
    last = result["stderr"].splitlines()[-1]
    assert "Client #2" in last and "dp_epsilon" in last and "resume" in last, result


def test_simulation_survives_blocked_server_loop(tmp_path):
    result = run_probe(tmp_path / "slow", "socket_slow_test", timeout=60)
    assert not result["timed_out"] and not result["forced"], result
    assert result["returncode"] == 0 and not result["survivors"], result
    assert sum(e["event"] == "server_aggregate" for e in result["events"]) == 2


def test_central_completion_stops_edges_and_leaf_clients(tmp_path):
    result = run_probe(tmp_path / "silos", "socket_silos", timeout=90)
    assert not result["timed_out"] and not result["forced"], result
    assert result["returncode"] == 0 and not result["survivors"], result
    returned = [
        e["process_client_id"]
        for e in result["events"]
        if e["event"] == "child_returned"
    ]
    assert sorted(returned) == [1, 2, 3, 4], result
