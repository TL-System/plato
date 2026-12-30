"""Load a run's TOML settings and command-line options."""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import tomllib
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from munch import Munch

from plato.utils.checkpoint_paths import checkpoint_name
from plato.utils.known_settings import validate_settings, warn_about_misspelled_settings


class ConfigNode(Munch):
    """Dictionary-like container with dot access and `_replace` compatibility."""

    @classmethod
    def from_object(cls, obj: Any) -> Any:
        """Recursively convert mappings into ``ConfigNode`` instances."""
        if isinstance(obj, dict):
            return cls({key: cls.from_object(value) for key, value in obj.items()})
        if isinstance(obj, list):
            return [cls.from_object(item) for item in obj]
        return obj

    def _replace(self, **updates: Any) -> ConfigNode:
        """Return a new instance with the provided fields updated."""
        return type(self).from_object({**self, **updates})

    def _asdict(self) -> dict[str, Any]:
        """Return a plain dictionary representation of the node."""
        return {key: self._to_plain(value) for key, value in self.items()}

    @classmethod
    def _to_plain(cls, value: Any) -> Any:
        if isinstance(value, ConfigNode):
            return value._asdict()
        if isinstance(value, list):
            return [cls._to_plain(item) for item in value]
        return value


class TomlConfigLoader:
    """Load TOML configuration files with simple include semantics."""

    def __init__(self, root_path: Path) -> None:
        self._root_path = Path(root_path)

    def load(self) -> Any:
        """Load and resolve the configuration rooted at ``root_path``."""
        return self._load_file(self._root_path.resolve(), set())

    def _load_file(self, filename: Path, seen: set[Path]) -> Any:
        if filename in seen:
            raise ValueError(f"Circular include detected while loading {filename}.")
        seen.add(filename)
        try:
            with filename.open("rb") as handle:
                data = tomllib.load(handle)
            return self._resolve(data, filename.parent, seen)
        finally:
            seen.remove(filename)

    def _resolve(self, value: Any, base_dir: Path, seen: set[Path]) -> Any:
        if isinstance(value, dict):
            if set(value.keys()) == {"null"} and value["null"] is True:
                return None
            if "include" in value:
                include_spec = value["include"]
                overrides = {k: v for k, v in value.items() if k != "include"}
                included = self._resolve_include(include_spec, base_dir, seen)
                resolved_overrides = (
                    self._resolve(overrides, base_dir, seen) if overrides else {}
                )
                return self._merge(included, resolved_overrides)
            return {
                key: self._resolve(item, base_dir, seen) for key, item in value.items()
            }
        if isinstance(value, list):
            resolved_list = [self._resolve(item, base_dir, seen) for item in value]
            if resolved_list and all(
                item is None
                or (isinstance(item, dict) and set(item.keys()) == {"value"})
                for item in resolved_list
            ):
                normalized_list = []
                for item in resolved_list:
                    if item is None:
                        normalized_list.append(None)
                    else:
                        normalized_list.append(item["value"])
                return normalized_list
            return resolved_list
        return value

    def _resolve_include(
        self, include_spec: Any, base_dir: Path, seen: set[Path]
    ) -> Any:
        if isinstance(include_spec, str):
            include_path = self._resolve_path(include_spec, base_dir)
            return self._load_file(include_path, seen)
        if isinstance(include_spec, list):
            aggregated: Any = None
            for entry in include_spec:
                included = self._resolve_include(entry, base_dir, seen)
                aggregated = (
                    included
                    if aggregated is None
                    else self._merge(aggregated, included)
                )
            return aggregated
        raise TypeError("Include directive must be a string or list of strings.")

    @staticmethod
    def _merge(base: Any, override: Any) -> Any:
        if base is None:
            return override
        if override is None:
            return base
        if isinstance(base, dict) and isinstance(override, dict):
            merged = dict(base)
            for key, value in override.items():
                merged[key] = TomlConfigLoader._merge(merged.get(key), value)
            return merged
        if isinstance(base, list) and isinstance(override, list):
            return base + override
        return override

    @staticmethod
    def _resolve_path(candidate: str, base_dir: Path) -> Path:
        path = (base_dir / candidate).resolve()
        return path


def _arguments(
    path: str | Path = "./config.toml", base: str | Path | None = None
) -> argparse.Namespace:
    return argparse.Namespace(
        config=os.fspath(path),
        base=os.fspath(base) if base is not None else None,
        id=None,
        port=None,
        server=None,
        cpu=False,
        mps=False,
        resume=False,
        log="info",
    )


def _configure_logging(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level}")
    logging.basicConfig(
        format="[%(levelname)s][%(asctime)s]: %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger().setLevel(numeric_level)


def _command_line() -> tuple[Path, argparse.Namespace]:
    parser = argparse.ArgumentParser()
    if not parser.prog.startswith("uv run "):
        parser.prog = f"uv run {parser.prog}"
    parser.add_argument("-i", "--id", type=int, help="Unique client ID.")
    parser.add_argument("-p", "--port", type=int, help="Server port number.")
    parser.add_argument("-c", "--config", help="Federated learning configuration file.")
    parser.add_argument(
        "-b", "--base", help="Base path for datasets, models, checkpoints and results."
    )
    parser.add_argument("-s", "--server", help="Server hostname and port number.")
    parser.add_argument("-u", "--cpu", action="store_true", help="Use CPU.")
    parser.add_argument("-m", "--mps", action="store_true", help="Use MPS.")
    parser.add_argument(
        "-r", "--resume", action="store_true", help="Resume an interrupted session."
    )
    parser.add_argument("-l", "--log", help="Log level.")
    args = parser.parse_args(namespace=_arguments())
    _configure_logging(args.log)
    filename = os.environ.get("config_file", args.config)
    path = Path(filename)
    if not path.is_file():
        if "config_file" in os.environ:
            hint = "Correct or unset the config_file environment variable."
        else:
            hint = (
                "Please provide one using the '-c' option.\n"
                f"{parser.format_usage().strip()}"
            )
        raise SystemExit(f"No such configuration file: {filename}. {hint}")
    return path, args


class Config:
    """The active run. Only first use without an explicit load reads the CLI."""

    _instance: ClassVar[Config | None] = None
    args: argparse.Namespace
    config_path: Path
    clients: Any
    server: Any
    data: Any
    evaluation: Any
    trainer: Any
    algorithm: Any
    results: Any
    general: Any
    parameters: Any
    params: dict[str, Any]
    client_sleep_times: np.ndarray | None

    def __new__(cls) -> Config:
        if cls._instance is None:
            return cls._load(*_command_line())
        return cls._instance

    @classmethod
    def load(cls, path: str | Path, *, base: str | Path | None = None) -> Config:
        """Start a run from TOML without reading arguments or configuring logging."""
        return cls._load(Path(path), _arguments(path, base))

    @classmethod
    def reset(cls) -> None:
        """Discard the active run so the next Config() reads the command line."""
        cls._instance = None

    @classmethod
    def _load(cls, path: Path, args: argparse.Namespace) -> Config:
        settings = ConfigNode.from_object(TomlConfigLoader(path).load())
        if args.port is not None:
            settings.server.port = args.port
            if args.id is None:
                args.port = None
        if args.server is not None:
            if ":" not in args.server:
                raise ValueError("Server specification must be in 'host:port' format.")
            address, port = args.server.split(":", 1)
            settings.server.address = address
            settings.server.port = int(port)

        if args.id is None and multiprocessing.current_process().name == "MainProcess":
            warn_about_misspelled_settings(settings)
        validate_settings(settings)

        config = super().__new__(cls)
        config.args = args
        config.config_path = path
        config.clients = settings.clients
        config.server = settings.server
        config.data = settings.data
        config.trainer = settings.trainer
        config.trainer.setdefault("model_name", "custom")
        config.algorithm = settings.algorithm
        # Sections that a run may leave out, and those of your own method.
        for section in settings.keys() - vars(config).keys():
            setattr(config, section, settings[section])

        config.client_sleep_times = None
        if config.clients.get("speed_simulation"):
            config.simulate_client_speed()
        config._prepare_paths()
        # Failed reads, validation and directory creation leave the old run intact.
        cls._instance = config
        return config

    def _prepare_paths(self) -> None:
        base = self.args.base
        if base is None:
            self.args.base = "./runtime"
            base = getattr(self, "general", {}).get("base_path", self.args.base)
        results = getattr(self, "results", {})
        self.params = {
            "run_id": os.getpid(),
            "base_path": base,
            "data_path": os.path.join(base, self.data.get("data_path", "data")),
            "model_path": os.path.join(
                base, self.server.get("model_path", "models/pretrained")
            ),
            "checkpoint_path": os.path.join(
                base,
                self.server.get("checkpoint_path", "checkpoints"),
                checkpoint_name(self.trainer.model_name),
            ),
            "result_path": os.path.join(base, results.get("result_path", "results")),
            "result_types": results.get("types", "round, accuracy, elapsed_time"),
        }
        for name in ("base_path", "model_path", "checkpoint_path", "result_path"):
            os.makedirs(self.params[name], exist_ok=True)

    def worker(self, target: Callable[..., None]) -> Callable[..., None]:
        """Pass the resolved settings with a spawned process's existing arguments."""
        return partial(_run_worker, vars(self), target)

    @staticmethod
    def node_from_dict(obj: Any) -> Any:
        """Construct a ConfigNode recursively from a plain mapping."""
        return ConfigNode.from_object(obj)

    def simulate_client_speed(self) -> np.ndarray:
        """Draw a repeatable delay per client without changing the global RNG."""
        rng = np.random.RandomState(self.clients.get("random_seed", 1))
        limit = self.clients.get("max_sleep_time", 60)
        count = int(self.clients.get("total_clients", 0))
        if count <= 0:
            raise ValueError(
                "total_clients must be a positive integer for speed simulation."
            )

        dist = self.clients.get("simulation_distribution", {})
        name = dist.get("distribution", "pareto").lower()
        if name == "normal":
            times = rng.normal(dist.get("mean", 0.0), dist.get("sd", 1.0), count)
        elif name == "pareto":
            times = rng.pareto(dist.get("alpha", 1.0), count)
        elif name == "zipf":
            times = rng.zipf(dist.get("s", 2.0), count)
        elif name == "uniform":
            times = rng.uniform(dist.get("low", 0.0), dist.get("high", limit), count)
        else:
            raise ValueError(
                f"Unknown clients.simulation_distribution.distribution {name!r}. "
                "Choose pareto, normal, zipf or uniform."
            )
        self.client_sleep_times = np.clip(times, 0, limit)
        return self.client_sleep_times

    def is_edge_server(self) -> bool:
        """Whether this is an edge server in cross-silo FL."""
        return self.args.port is not None and bool(
            getattr(self.algorithm, "cross_silo", False)
        )

    def is_central_server(self) -> bool:
        """Whether this is the central server in cross-silo FL."""
        return self.args.port is None and bool(
            getattr(self.algorithm, "cross_silo", False)
        )

    def gpu_count(self) -> int:
        """Return the number of GPUs available for training."""
        import torch

        if torch.cuda.is_available():
            return torch.cuda.device_count()
        if self.args.mps and torch.backends.mps.is_built():
            return 1
        return 0

    def device(self) -> str:
        """Choose the training device, keeping a client on the same GPU."""
        if self.args.cpu:
            return "cpu"

        import torch

        if self.args.mps and torch.backends.mps.is_built():
            return "mps"
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            if self.gpu_count() > 1 and isinstance(self.args.id, int):
                return f"cuda:{self.args.id % torch.cuda.device_count()}"
            return "cuda:0"
        return "cpu"


def _run_worker(state, target, *args, **kwargs):
    """Install the parent's run before calling the client, train or test entrypoint."""
    config = object.__new__(Config)
    vars(config).update(state)
    config.params["run_id"] = os.getpid()
    Config._instance = config
    _configure_logging(config.args.log)
    target(*args, **kwargs)
