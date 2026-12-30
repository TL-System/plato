"""Isolated qualification of retained model-search paths and local selectors."""

from __future__ import annotations

import importlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest

pytestmark = [pytest.mark.runtime, pytest.mark.retained_model_search]
REPOSITORY = Path(__file__).resolve().parents[2]
CONFIGS = {
    "anycostfl": "examples/model_search/anycostfl/example_ResNet.toml",
    "fedrolex": "examples/model_search/fedrolex/example_ResNet.toml",
    "heterofl": "examples/model_search/heterofl/heterofl_resnet18_dynamic.toml",
    "sysheterofl": "examples/model_search/sysheterofl/config_ResNet152.toml",
    "dlg": "examples/gradient_leakage_attacks/fedavg_resnet18_cifar100.toml",
}


def _group_members(group: int) -> list[int]:
    """Observe only the process group created for this worker."""
    rows = subprocess.check_output(
        ["ps", "-axo", "pid=,pgid=,stat="], text=True
    ).splitlines()
    return [
        int(fields[0])
        for row in rows
        if len(fields := row.split()) >= 3
        and int(fields[1]) == group
        and not fields[2].startswith("Z")
    ]


def _run_case(
    directory: Path,
    family: str,
    case: str,
    timeout: int,
    *,
    variant: str = "",
    rounds: int = 1,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    """Run a main-guarded worker, keeping its config, logs and containment receipt."""
    from plato.utils import toml_writer

    directory.mkdir()
    source = REPOSITORY / CONFIGS[family]
    config = tomllib.loads(source.read_text())
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    overlays: dict[str, Any] = {
        "clients": {
            "total_clients": 2,
            "per_round": 2,
            "comm_simulation": False,
            "compute_comm_time": False,
            "do_test": False,
        },
        "server": {"port": port, "simulate_wall_time": False, "random_seed": 1234},
        "trainer": {
            "rounds": rounds,
            "epochs": 1,
            "batch_size": 2,
        },
        "data": {
            "download": False,
            "sampler": "all_inclusive",
            "testset_sampler": "all_inclusive",
            "testset_size": 2,
        },
        "parameters": {"limitation": {"activated": case == "budget"}},
    }
    if case == "checkpoint":
        # Run two clients in their own processes with fixed logical partitions.
        del config["trainer"]["max_concurrency"]
        del config["trainer"]["target_accuracy"]
        overlays["server"]["random_seed"] = 10
        overlays["data"].update(sampler="iid", partition_size=3)
    else:
        overlays["trainer"]["max_concurrency"] = 2
    if family == "sysheterofl":
        overlays["clients"]["per_round"] = 1
        cast(dict[str, Any], overlays["parameters"]["limitation"]).update(max_loop=1)
        cast(dict[str, Any], overlays["parameters"])["distillation"] = {"iterations": 2}
    if family == "dlg":
        cast(dict[str, Any], overlays["trainer"])["model_type"] = "resnet"
        if variant == "lenet":
            cast(dict[str, Any], overlays["trainer"])["model_name"] = "lenet"
            overlays["data"]["datasource"] = "CIFAR100"

    def update(target: dict[str, Any], patch: dict[str, Any]) -> None:
        for key, value in patch.items():
            if isinstance(value, dict):
                update(target.setdefault(key, {}), value)
            else:
                target[key] = value

    update(config, overlays)
    toml_writer.dump(config, directory / "config.toml")
    (directory / "overlay.json").write_text(json.dumps(overlays, indent=2) + "\n")
    env = {
        **os.environ,
        "PYTHONPATH": str(REPOSITORY),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PLATO_RETENTION_ROOT": str(directory),
        "PLATO_RETENTION_FAMILY": family,
        "PLATO_RETENTION_CASE": case,
        "PLATO_RETENTION_VARIANT": variant,
        "config_file": str(directory / "config.toml"),
    }
    command = [
        sys.executable,
        "-B",
        "-m",
        "tests.integration.model_search_retention_worker",
        "-u",
        "-c",
        str(directory / "config.toml"),
        "-b",
        str((resume_from or directory) / "runtime"),
    ]
    if resume_from is not None:
        command.append("--resume")
    cwd = REPOSITORY
    if case == "import" and variant == "example":
        cwd = REPOSITORY / "examples" / "model_search" / family
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    observed = {process.pid}
    finished = threading.Event()

    def observe() -> None:
        while not finished.wait(0.05):
            observed.update(_group_members(process.pid))

    observer = threading.Thread(target=observe, daemon=True)
    observer.start()
    timed_out = False
    forced = []
    stdout = stderr = ""
    try:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        natural_deadline = time.monotonic() + 5
        while not timed_out and _group_members(process.pid):
            if time.monotonic() >= natural_deadline:
                break
            time.sleep(0.05)
        for name, number in (("TERM", signal.SIGTERM), ("KILL", signal.SIGKILL)):
            if not _group_members(process.pid):
                break
            forced.append(name)
            os.killpg(process.pid, number)
            deadline = time.monotonic() + 5
            while _group_members(process.pid) and time.monotonic() < deadline:
                time.sleep(0.05)
        if process.poll() is None:
            process.kill()
        stdout, stderr = process.communicate(timeout=5)
    finally:
        finished.set()
        observer.join(timeout=1)
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
    events = [
        json.loads(line)
        for path in sorted(directory.glob("events-*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    result = {
        "family": family,
        "case": case,
        "variant": variant,
        "command": command,
        "returncode": process.returncode,
        "timed_out": timed_out,
        "forced": forced,
        "survivors": _group_members(process.pid),
        "observed_pids": sorted(observed),
        "elapsed_seconds": time.monotonic() - started,
        "events": events,
        "overlay": overlays,
        "supplied_config_path": CONFIGS[family],
    }
    (directory / "stdout.log").write_text(stdout)
    (directory / "stderr.log").write_text(stderr)
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    assert not timed_out and not forced and not result["survivors"], result
    assert process.returncode == 0, stderr + stdout
    assert "was never awaited" not in stderr and "Task was destroyed" not in stderr
    assert any(event["event"] == "success" for event in events), result
    return result


@pytest.mark.parametrize("family", ["anycostfl", "fedrolex", "heterofl"])
def test_retained_width_round(tmp_path: Path, family: str) -> None:
    result = _run_case(tmp_path / family, family, "socket", 90)
    selected = [
        event for event in result["events"] if event["event"] == "selected_rate"
    ]
    assert [event["rate"] for event in selected] == [0.25, 0.5]
    assert {event["client_id"] for event in selected} == {1, 2}
    assert sorted(
        event["samples"]
        for event in result["events"]
        if event["event"] == "client_trained"
    ) == [2, 6]
    assert any(e["event"] == "aggregation_oracle" for e in result["events"])


@pytest.mark.parametrize("family", ["anycostfl", "fedrolex", "heterofl"])
def test_resume_replays_client_limits(temp_config, monkeypatch, family):
    import random

    import numpy as np
    import torch

    from plato.config import ConfigNode

    monkeypatch.syspath_prepend(str(REPOSITORY / "examples/model_search" / family))
    module = importlib.import_module(f"{family}_server")
    temp_config.server.do_test = False
    temp_config.trainer.rounds = 2
    temp_config.parameters.limitation = ConfigNode(
        activated=True, min_size=1, max_size=20, min_flops=30, max_flops=100
    )

    def make_server():
        server = module.Server(model=lambda: torch.nn.Linear(2, 1))
        server.configure()
        # Observe the limits before the search rounds them to model widths.
        server.algorithm.choose_rate = lambda limits, model: limits
        return server

    def limits(server):
        server.current_round += 1
        return [server.customize_server_response({}, i)["rate"] for i in (2, 1)]

    random.seed(17)
    np.random.seed(17)
    server = make_server()
    first = limits(server)
    server.save_to_checkpoint()
    second = limits(server)
    assert first != second and second[0] != second[1]
    assert all(1 <= size <= 20 and 30 <= cost <= 100 for size, cost in second)

    random.seed(99)
    np.random.seed(99)
    resumed = make_server()
    resumed._resume_from_checkpoint()
    assert limits(resumed) == second


def test_heterofl_updates_batch_statistics_without_testing(temp_config, monkeypatch):
    import torch
    from torch.utils.data import TensorDataset

    from plato.config import ConfigNode

    monkeypatch.syspath_prepend(str(REPOSITORY / "examples/model_search/heterofl"))
    module = importlib.import_module("heterofl_server")
    temp_config.server.do_test = False
    temp_config.parameters.limitation = ConfigNode(activated=False)

    class TrainingOnly:
        def get_train_set(self):
            return TensorDataset(torch.ones(4, 1, 2, 2), torch.zeros(4))

    server = module.Server(
        model=lambda: torch.nn.BatchNorm2d(1),
        datasource=TrainingOnly,
        algorithm=module.HeteroAlgorithm,
    )
    server.configure()
    server.current_round = 1
    server.weights_aggregated([])
    assert server.testset is None
    assert server.trainer.model.num_batches_tracked.item() == 2


def test_heterofl_checkpoint_resume(tmp_path: Path) -> None:
    import torch

    from plato.serialization.safetensor import deserialize_tree

    control = tmp_path / "control"
    split = tmp_path / "split"
    _run_case(control, "heterofl", "checkpoint", 90, rounds=2)
    _run_case(split, "heterofl", "checkpoint", 90)
    resumed = _run_case(
        tmp_path / "resume", "heterofl", "checkpoint", 90, rounds=2, resume_from=split
    )

    def checkpoint(root: Path, number: int) -> dict[str, torch.Tensor]:
        path = root / "runtime" / "checkpoints" / "resnet18"
        filename = f"checkpoint_resnet18_{number}.safetensors"
        return deserialize_tree((path / filename).read_bytes())

    first = checkpoint(control, 1)
    second = checkpoint(control, 2)
    assert not torch.equal(first["conv1.weight"], second["conv1.weight"])
    for state in (first, second):
        assert state["bn4.num_batches_tracked"].item() == 3
    inputs = [
        e for e in resumed["events"] if e["event"] == "client_replaced_before_load"
    ]
    assert sorted((e["round"], e["client_id"]) for e in inputs) == [(2, 1), (2, 2)]
    # Every width includes the entire classifier bias.
    assert all(e["classifier_bias"] == first["linear.bias"].tolist() for e in inputs)
    torch.testing.assert_close(checkpoint(split, 2), second, rtol=0, atol=0)
    exported = split / "runtime" / "models" / "pretrained" / "resnet18.safetensors"
    torch.testing.assert_close(
        deserialize_tree(exported.read_bytes()), second, rtol=0, atol=0
    )


@pytest.mark.parametrize("family", ["anycostfl", "fedrolex", "heterofl"])
def test_retained_activated_budget(tmp_path: Path, family: str) -> None:
    _run_case(tmp_path / family, family, "budget", 30)


@pytest.mark.parametrize("family", ["anycostfl", "fedrolex", "heterofl", "sysheterofl"])
def test_configured_server_trainer(tmp_path: Path, family: str) -> None:
    _run_case(tmp_path / family, family, "trainer", 30)


@pytest.mark.parametrize("case", ["search", "minimum", "infeasible", "distillation"])
def test_sysheterofl_server(tmp_path: Path, case: str) -> None:
    _run_case(tmp_path / case, "sysheterofl", case, 60)


def test_sysheterofl_subnet_round(tmp_path: Path) -> None:
    _run_case(tmp_path / "sysheterofl", "sysheterofl", "subnet", 180)


@pytest.mark.parametrize("model_name", ["lenet", "resnet_18"])
def test_dlg_model_update(tmp_path: Path, model_name: str) -> None:
    _run_case(tmp_path / model_name, "dlg", "update", 90, variant=model_name)


@pytest.mark.parametrize("family", ["anycostfl", "fedrolex", "heterofl", "dlg"])
def test_unsupported_model_selection(tmp_path: Path, family: str) -> None:
    _run_case(tmp_path / family, family, "selector", 15)


@pytest.mark.parametrize(
    "family,location",
    [
        (family, location)
        for family in ("anycostfl", "fedrolex", "heterofl")
        for location in ("root", "example")
    ],
    ids=[
        f"{family}-{location}"
        for family in ("anycostfl", "fedrolex", "heterofl")
        for location in ("root", "example")
    ],
)
def test_retained_entrypoint_import(tmp_path: Path, family: str, location: str) -> None:
    _run_case(tmp_path / family, family, "import", 15, variant=location)
