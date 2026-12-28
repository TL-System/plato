"""Shared test fixtures and collection defaults."""

import importlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from plato.config import Config
from tests.integration.utils import (
    configure_environment,
    isolated_config_state,
)
from tests.test_utils.fakes import (
    FakeDatasource,
    FakeModel,
    IdentityLifecycleStrategy,
    InMemoryReportingStrategy,
    NoOpCommunicationStrategy,
    RecordingPayloadStrategy,
    StaticTrainingStrategy,
    WeightedAverageAggregation,
)

OPTIONAL_SUITES = {"mlx_native", "llm_eval"}


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Exclude optional suites unless a path inside them was requested."""
    if collection_path.name not in OPTIONAL_SUITES:
        return None
    # Pytest merges overlapping paths such as "tests tests/mlx_native".
    for arg in config.args:
        if Path(arg.partition("::")[0]).resolve().is_relative_to(collection_path):
            return None
    return True


def pytest_sessionstart(session: pytest.Session) -> None:
    """Only the explicit base-dependency CI run may omit the test extras."""
    if os.environ.get("PLATO_TEST_BASE") == "1":
        return
    for package in ("opacus", "kazoo", "gymnasium"):
        try:
            importlib.import_module(package)
        except ImportError as exc:
            raise pytest.UsageError(
                f"Cannot import {package}. Install the test group with "
                f"uv sync --locked --group test. {exc}"
            ) from exc


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Keep optional suites selectable with their directory markers."""
    for item in items:
        marker = item.path.parent.name
        if marker in OPTIONAL_SUITES:
            item.add_marker(marker)


@pytest.fixture(autouse=True)
def isolate_test_state():
    """Restore Config and CPU RNGs without creating loops or accelerator state."""
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state()
    previous_path = sys.path[:]
    try:
        with isolated_config_state():
            yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        sys.path[:] = previous_path


@pytest.fixture
def temp_config(tmp_path):
    """Provide an isolated configuration for tests relying on Config."""

    config_data = {
        "clients": {
            "type": "simple",
            "total_clients": 2,
            "per_round": 2,
            "do_test": False,
        },
        "server": {"address": "127.0.0.1", "port": 8000},
        "data": {
            "datasource": "toy",
            "partition_size": 4,
            "sampler": "iid",
            "random_seed": 1,
        },
        "trainer": {
            "type": "basic",
            "rounds": 1,
            "epochs": 1,
            "batch_size": 2,
            "optimizer": "SGD",
            "model_name": "toy_model",
        },
        "algorithm": {"type": "fedavg"},
        "parameters": {"optimizer": {"lr": 0.1, "momentum": 0.0, "weight_decay": 0.0}},
    }

    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    with configure_environment(config_data, runtime_root=runtime_root) as config:
        Config.args.id = 1
        yield config


@pytest.fixture
def fake_model_cls():
    """Return the lightweight fake model class for composing components."""
    return FakeModel


@pytest.fixture
def fake_datasource_cls():
    """Return the fake datasource class to create deterministic datasets."""
    return FakeDatasource


@pytest.fixture
def fake_training_strategy():
    """Instantiate a training strategy that skips optimisation."""
    return StaticTrainingStrategy()


@pytest.fixture
def fake_lifecycle_strategy(fake_datasource_cls):
    """Lifecycle strategy that injects fake datasource/trainer components."""
    return IdentityLifecycleStrategy(datasource_factory=fake_datasource_cls)


@pytest.fixture
def fake_reporting_strategy():
    """Reporting strategy storing the most recent report in memory."""
    return InMemoryReportingStrategy()


@pytest.fixture
def fake_communication_strategy():
    """Communication strategy that records outbound artefacts."""
    return NoOpCommunicationStrategy()


@pytest.fixture
def recording_payload_strategy():
    """Payload strategy that records lifecycle events for assertions."""
    return RecordingPayloadStrategy()


@pytest.fixture
def fake_aggregation_strategy():
    """Aggregation strategy performing a simple weighted average."""
    return WeightedAverageAggregation()
