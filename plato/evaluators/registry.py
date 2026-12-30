"""Registry for structured evaluator implementations."""

from __future__ import annotations

from typing import Any, Callable

from plato.config import Config

EvaluatorFactory = Callable[[dict[str, Any] | Any], Any]

_registered_evaluators: dict[str, EvaluatorFactory] = {}


def register(name: str, factory: EvaluatorFactory) -> None:
    """Register an evaluator factory under a short name."""
    _registered_evaluators[name] = factory


def unregister(name: str) -> None:
    """Remove an evaluator factory when present."""
    _registered_evaluators.pop(name, None)


def registered_names() -> list[str]:
    """Return registered evaluator names sorted for stable diagnostics."""
    return sorted(_registered_evaluators)


def _config_to_dict(config: Any) -> dict[str, Any] | Any:
    if config is None:
        return None
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "_asdict"):
        return config._asdict()
    return config


def configured_type(config: Any) -> str | None:
    """Validate the name without constructing an evaluator at startup."""
    if config is None:
        return None
    evaluator_type = (
        config.get("type")
        if isinstance(config, dict)
        else getattr(config, "type", None)
    )
    if not isinstance(evaluator_type, str) or not evaluator_type.strip():
        raise ValueError("[evaluation] requires a non-empty string for 'type'.")

    if evaluator_type not in _registered_evaluators:
        raise ValueError(
            f"No such evaluator: {evaluator_type}. Registered evaluators: {registered_names()}"
        )

    return evaluator_type


def get(config: Any | None = None):
    """Resolve the configured evaluator instance, or ``None`` when disabled."""
    if config is None:
        config = getattr(Config(), "evaluation", None)
    evaluator_type = configured_type(config)
    if evaluator_type is None:
        return None
    return _registered_evaluators[evaluator_type](_config_to_dict(config))
