"""Client and server lifetimes over real loopback sockets."""

import asyncio
import os
import subprocess
import sys
import time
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
    config["trainer"]["target_perplexity"] = 5
    toml_writer.dump(config, tmp_path / "client.toml")
    config["trainer"]["max_concurrency"] = 1
    toml_writer.dump(config, tmp_path / "server.toml")
    processes = []

    def start(name, client_id=None, *, via=port):
        log = tmp_path / f"{name}.log"
        args = ["-c", "server.toml" if client_id is None else "client.toml"]
        if client_id is not None:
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
async def device_link(port, *, delay=0):
    """Relay TCP bytes and optionally hold back the first model download."""
    delayed = False

    async def copy(reader, writer, pause=0):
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
        finally:
            writer.close()

    async def relay(reader, writer):
        source, target = await asyncio.open_connection("127.0.0.1", port)
        await asyncio.gather(copy(reader, target), copy(source, writer, delay))

    async with await asyncio.start_server(relay, "127.0.0.1", 0) as proxy:
        yield proxy.sockets[0].getsockname()[1]
        assert not delay or delayed


def test_slow_model_transfer_within_payload_timeout(peers):
    start, port = peers
    server = start("server")
    wait_for(server, "Running on")

    async def scenario():
        # The former ping window is 1 + 2 seconds in this harness.
        async with device_link(port, delay=5) as via:
            slow = start("slow", 2, via=via)
            other = start("other", 4)
            for proc, log in [slow, other, server]:
                assert await asyncio.to_thread(proc.wait, 40) == 0, log.read_text()
            assert "round 4 received [(2, 2), (4, 4)]" in server[1].read_text()

    asyncio.run(scenario())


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
    assert not list(tmp_path.glob("*/checkpoints/lenet5*.pkl"))


def test_rejected_devices_receive_a_reason_and_exit(peers):
    start, _ = peers
    server = start("server")
    wait_for(server, "Running on")
    start("original", 2)
    wait_for(server, "New client with id #2 arrived")
    duplicate = start("duplicate", 2)
    invalid = start("invalid", 6)
    for (proc, log), reason in [(duplicate, "already registered"), (invalid, "1 to 5")]:
        assert proc.wait(timeout=30) > 0, log.read_text()
        assert reason in log.read_text()
    assert server[0].poll() is None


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
