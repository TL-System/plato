"""
Helpers for integration smoke tests to provision configs and runtime context.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import random
import tempfile
from pathlib import Path
from typing import Generator

import numpy as np
import torch

from plato.config import Config
from plato.utils import toml_writer


@contextlib.contextmanager
def isolated_config_state() -> Generator[None]:
    """Restore the caller's run when a test or nested configuration ends."""
    previous = Config._instance
    Config.reset()
    try:
        yield
    finally:
        Config._instance = previous


def build_minimal_config(
    *,
    rounds: int = 1,
    clients_per_round: int = 1,
    total_clients: int = 2,
    model_name: str = "lenet5",
    trainer_type: str = "basic",
) -> dict:
    """Create a minimal config dictionary suitable for smoke tests."""
    return {
        "clients": {
            "type": "simple",
            "total_clients": total_clients,
            "per_round": clients_per_round,
            "do_test": False,
        },
        "server": {
            "address": "127.0.0.1",
            "port": 8000,
            "random_seed": 1,
            "simulate_wall_time": True,
        },
        "data": {
            "datasource": "toy",
            "partition_size": 4,
            "sampler": "iid",
            "random_seed": 1,
        },
        "trainer": {
            "type": trainer_type,
            "rounds": rounds,
            "epochs": 1,
            "batch_size": 2,
            "optimizer": "SGD",
            "model_name": model_name,
        },
        "algorithm": {"type": "fedavg"},
        "parameters": {
            "optimizer": {
                "lr": 0.01,
                "momentum": 0.0,
                "weight_decay": 0.0,
            }
        },
    }


@contextlib.contextmanager
def configure_environment(
    config_dict: dict, *, runtime_root: Path | None = None
) -> Generator[Config]:
    """Load real TOML in a temporary runtime, also usable from child processes."""
    with tempfile.TemporaryDirectory() as tmp_dir, isolated_config_state():
        root = (runtime_root or Path(tmp_dir)).resolve()
        config_path = root / "config.toml"
        config_data = copy.deepcopy(config_dict)
        # Absolute paths in input configs must not escape the test runtime root.
        config_data.setdefault("data", {})["data_path"] = "data"
        server = config_data.setdefault("server", {})
        server.update(model_path="models", checkpoint_path="checkpoints")
        config_data.setdefault("results", {})["result_path"] = "results"
        toml_writer.dump(config_data, config_path)
        config = Config.load(config_path, base=root)
        config.args.id = 0
        config.args.cpu = True
        Path(config.params["data_path"]).mkdir(parents=True, exist_ok=True)
        yield config


def async_run(coro):
    """Utility to execute the coroutine using asyncio.run (Python 3.7+)."""
    return asyncio.run(coro)


def random_states(server) -> dict:
    """Return every random state of a server, in a form that `torch.save` keeps."""
    name, keys, *rest = np.random.get_state()
    return {
        "selection": server.context.rng.getstate(),
        "python": random.getstate(),
        "numpy": [name, keys.tolist(), *rest],
        "torch": torch.get_rng_state(),
    }
