"""Where a client keeps its private state between rounds."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from plato.config import Config
from plato.serialization.safetensor import deserialize_tree, serialize_tree
from plato.utils.checkpoint_paths import checkpoint_name, checkpoint_path

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import Tensor
    from torch.nn import Module
    from torch.optim import Optimizer

    from plato.trainers.strategies.base import TrainingContext


def local_layer_keys(
    model: Module, state: Mapping[str, Tensor] | None = None
) -> set[str]:
    """Find every name of each private parameter or buffer in this model."""
    config = Config().algorithm
    local = set(getattr(config, "local_layer_names", ()))
    if not local:
        return set()
    components = {
        part
        for name, _ in model.named_parameters(remove_duplicate=False)
        for part in name.split(".")
    }
    if unknown := local - components:
        raise ValueError(
            "local_layer_names matched no parameter: " + ", ".join(sorted(unknown))
        )

    if state is None:
        state = model.state_dict(keep_vars=True)
    aliases: dict[int, list[str]] = {}
    for key, tensor in state.items():
        aliases.setdefault(id(tensor), []).append(key)

    shared = getattr(config, "global_layer_names", ())
    keys = set()
    for names in aliases.values():
        if not any(local.intersection(name.split(".")) for name in names):
            continue
        if len(names) > 1 and any(layer in name for layer in shared for name in names):
            raise ValueError(
                f"Tied weights {', '.join(names)} cannot be both private and shared."
            )
        keys.update(names)
    return keys


def private_state_path(
    method: str,
    client_id: int,
    state: str,
    *,
    suffix: str = ".pth",
    root: str | None = None,
) -> str:
    """Resolve one client's state file for the current run and method."""
    params = Config().params
    session = params.get("session_id")
    # An edge server builds its trainer before the central server sends the ID.
    folder = Path("private", checkpoint_name(session) if session else "")
    filename = checkpoint_name(
        Config().trainer.model_name, client_id, state, suffix=suffix
    )
    path = checkpoint_path(
        root or params["model_path"], folder / checkpoint_name(method) / filename
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return path


class PrivateState:
    """The result of one assignment and the version it can restart from."""

    def __init__(
        self, method: str, context: "TrainingContext", *, root: str | None = None
    ) -> None:
        directory = Path(
            private_state_path(method, context.client_id, "state", suffix="", root=root)
        )
        number = context.current_round
        global_round = context.current_global_round
        if global_round:
            number += (global_round - 1) * Config().algorithm.local_rounds
        # A final personalization must never seed a later extension of the run.
        final = not global_round and number > Config().trainer.rounds
        version = "personalization" if final else str(number)
        self.path = directory / f"{version}.safetensors"
        self.number = number

    def previous(self) -> Path | None:
        """Find the last regular visit strictly before this one, allowing gaps."""
        versions = (
            p
            for p in self.path.parent.glob("*.safetensors")
            if p.stem.isdecimal() and int(p.stem) < self.number
        )
        return max(versions, key=lambda p: int(p.stem), default=None)

    def load(self) -> Any:
        """Return None only for a first visit. A damaged checkpoint is an error."""
        previous = self.previous()
        if previous is None:
            return None
        return deserialize_tree(previous.read_bytes())

    def save(self, state: Any) -> None:
        """Publish a complete result and retain its predecessor for a retry."""
        directory = self.path.parent
        directory.mkdir(parents=True, exist_ok=True)
        previous = self.previous()
        with NamedTemporaryFile(dir=directory, delete_on_close=False) as temporary:
            temporary.write(serialize_tree(state))
            temporary.close()
            os.replace(temporary.name, self.path)
        for path in directory.glob("*.safetensors"):
            if path not in (previous, self.path):
                path.unlink()


def restore_optimizer(optimizer: "Optimizer", saved: dict[str, Any]) -> None:
    """Keep this run's rates and rebind the saved slots to the new parameters."""
    groups = [
        {**old, **new, "params": old["params"]}
        for old, new in zip(
            saved["param_groups"], optimizer.state_dict()["param_groups"], strict=True
        )
    ]
    # Safetensor trees have string keys. PyTorch uses integer parameter indices.
    slots = {int(index): slot for index, slot in saved["state"].items()}
    optimizer.load_state_dict({"state": slots, "param_groups": groups})
