"""Look up built-ins by import path and user entries by object."""

from __future__ import annotations

import importlib
from collections.abc import Iterator, MutableMapping
from importlib.util import find_spec
from types import ModuleType
from typing import cast

_EXTRAS = {"opacus": "dp", "lightly": "ssl", "lighteval": "llm_eval", "mlx": "mlx"}


def check_package(package: str) -> None:
    """Check a later dependency without importing it in this process."""
    if find_spec(package) is None:
        extra = _EXTRAS.get(package)
        command = f"uv sync --extra {extra}" if extra else f"uv pip install {package}"
        raise ModuleNotFoundError(
            f"This run needs {package} (install it with `{command}`).", name=package
        ) from None


def load_module(path: str) -> ModuleType:
    """Preserve the original error if an installed package fails to import."""
    try:
        return importlib.import_module(path)
    except ModuleNotFoundError as error:
        package = (error.name or "").partition(".")[0]
        if package in _EXTRAS or package in {
            "boto3",
            "datasets",
            "peft",
            "scipy",
            "tenseal",
            "timm",
            "torchvision",
            "transformers",
        }:
            check_package(package)
        raise


class Registry[T](MutableMapping[str, T]):
    """Resolve a built-in module or module:class only when its value is read."""

    def __init__(self, paths: dict[str, str]) -> None:
        self._entries: dict[str, str | T] = dict(paths)

    def is_builtin(self, name: str) -> bool:
        """An assignment replaces the built-in and its dependencies."""
        return isinstance(self._entries.get(name), str)

    def __getitem__(self, name: str) -> T:
        entry = self._entries[name]
        if not isinstance(entry, str):
            return entry
        path, _, attr = entry.partition(":")
        module = load_module(path)
        return getattr(module, attr) if attr else cast(T, module)

    def __setitem__(self, name: str, value: T) -> None:
        self._entries[name] = value

    def __delitem__(self, name: str) -> None:
        del self._entries[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries
