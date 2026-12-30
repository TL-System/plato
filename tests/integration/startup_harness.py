"""Fresh-process startup probes with task-owned watchdog containment."""

from __future__ import annotations

import errno
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import psutil

from plato.utils import toml_writer

REPO = Path(__file__).resolve().parents[2]


def available_port(*offsets: int) -> int:
    """Choose a loopback port with space for any local edge servers."""
    for _ in range(10):
        with ExitStack() as stack:
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            if port + max(offsets, default=0) > 65535:
                continue
            try:
                for offset in offsets:
                    edge = stack.enter_context(socket.socket())
                    edge.bind(("127.0.0.1", port + offset))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
            else:
                return port
    raise OSError("Could not reserve loopback ports for the edge servers.")


def run_probe(
    directory: Path,
    case: str,
    *,
    timeout: float = 30,
    interpreter: str = sys.executable,
    collision_attempt: int = 0,
    **options,
) -> dict:
    """Drain output, retain process identities, and contain only owned processes."""
    directory.mkdir(parents=True)
    port = available_port(3, 4) if case == "socket_silos" else available_port()
    config = {
        "clients": {
            "type": "simple",
            "total_clients": 2,
            "per_round": 2,
            "do_test": False,
            "comm_simulation": False,
        },
        "server": {
            "address": "127.0.0.1",
            "port": port,
            "random_seed": 7,
            "do_test": False,
            "disable_clients": True,
        },
        "data": {
            "datasource": "startup_tiny",
            "sampler": "all_inclusive",
            "random_seed": 7,
        },
        "trainer": {
            "type": "basic",
            "rounds": 1,
            "epochs": 1,
            "batch_size": 2,
            "optimizer": "SGD",
            "model_name": "startup_tiny",
        },
        "algorithm": {"type": "fedavg"},
        "parameters": {
            "optimizer": {"lr": 0.1, "momentum": 0.0, "weight_decay": 0.0},
        },
        "general": {"base_path": str(directory)},
    }
    if case.startswith("socket"):
        config["server"]["disable_clients"] = False
    if case == "socket_crash" and options.get("private"):
        # Reassign the lost reply to the surviving worker.
        config["general"] = {**config["general"], "debug": False}
        config["trainer"].update(type="diff_privacy", max_concurrency=2)
    if case == "socket_stall":
        config["server"].update(ping_interval=1, ping_timeout=5)
    if case == "socket_slow_test":
        config["trainer"]["rounds"] = 2
    if case.startswith("edge") or case in ("central", "socket_silos"):
        config["algorithm"] = {
            **config["algorithm"],
            "cross_silo": True,
            "total_silos": 2 if case == "socket_silos" else 1,
            "local_rounds": 1,
        }
    toml_writer.dump(config, directory / "config.toml")
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "config_file": str(directory / "config.toml"),
        "PLATO_STARTUP_ROOT": str(directory),
        "PLATO_STARTUP_CASE": case,
        "PLATO_STARTUP_OPTIONS": json.dumps(options),
    }
    command = [interpreter, "-B", "-m", "tests.integration.startup_probe"]
    started = time.monotonic()
    proc = subprocess.Popen(
        command,
        cwd=directory,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    identities = {proc.pid: psutil.Process(proc.pid).create_time()}
    finished = threading.Event()

    def observe():
        while not finished.wait(0.02):
            for process in psutil.process_iter(["pid", "create_time"]):
                try:
                    if os.getpgid(process.pid) == proc.pid:
                        identities[process.pid] = process.create_time()
                except (ProcessLookupError, psutil.NoSuchProcess, PermissionError):
                    pass

    observer = threading.Thread(target=observe, daemon=True)
    observer.start()

    def survivors():
        live = []
        # Durable Process.start markers also cover very short-lived parent races.
        for path in directory.glob("events-*.jsonl"):
            for line in path.read_text().splitlines():
                event = json.loads(line)
                if event["event"] == "child_started":
                    identities[event["child_pid"]] = event["created"]
        for pid, created in list(identities.items()):
            try:
                process = psutil.Process(pid)
                if (
                    process.create_time() == created
                    and process.status() != psutil.STATUS_ZOMBIE
                ):
                    live.append(process)
            except psutil.NoSuchProcess:
                pass
        return live

    timed_out = False
    forced = []
    try:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stdout = stderr = ""
        if not timed_out:
            natural_deadline = time.monotonic() + 5
            while survivors() and time.monotonic() < natural_deadline:
                time.sleep(0.02)
        if survivors():
            forced.append("TERM")
            deadline = time.monotonic() + 5
            for process in survivors():
                try:
                    process.send_signal(signal.SIGTERM)
                except psutil.NoSuchProcess:
                    pass
            try:
                stdout, stderr = proc.communicate(
                    timeout=max(0.01, deadline - time.monotonic())
                )
            except subprocess.TimeoutExpired:
                pass
            while survivors() and time.monotonic() < deadline:
                time.sleep(0.02)
            if survivors():
                forced.append("KILL")
                deadline = time.monotonic() + 5
                for process in survivors():
                    try:
                        process.kill()
                    except psutil.NoSuchProcess:
                        pass
                stdout, stderr = proc.communicate(
                    timeout=max(0.01, deadline - time.monotonic())
                )
                while survivors() and time.monotonic() < deadline:
                    time.sleep(0.02)
    finally:
        finished.set()
        observer.join(timeout=1)
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)
    events = []
    for path in sorted(directory.glob("events-*.jsonl")):
        events.extend(json.loads(line) for line in path.read_text().splitlines())
    result = {
        "case": case,
        "options": options,
        "command": command,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "forced": forced,
        "elapsed": time.monotonic() - started,
        "survivors": [p.pid for p in survivors()],
        "processes": identities,
        "events": events,
        "stdout": stdout,
        "stderr": stderr,
        "port": port,
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    bind_collision = any(
        event["event"] == "caller_error"
        and event["type"] == "OSError"
        and "address already in use" in event["message"]
        for event in events
    )
    if (
        case.startswith("socket")
        and bind_collision
        and collision_attempt < 2
        and not timed_out
        and not forced
        and not result["survivors"]
    ):
        retry = run_probe(
            directory / "bind-retry",
            case,
            timeout=timeout,
            interpreter=interpreter,
            collision_attempt=collision_attempt + 1,
            **options,
        )
        retry.setdefault("collision_retries", []).insert(
            0, {"result_path": str(directory / "result.json"), "port": port}
        )
        return retry
    return result
