"""Select the algorithm that operates on a trainer."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from plato.config import Config
from plato.registry import Registry

if TYPE_CHECKING:
    from plato.algorithms.base import Algorithm as AlgorithmBase

registered_algorithms: Registry[Callable[[Any], AlgorithmBase]] = Registry(
    {
        "fedavg": "plato.algorithms.fedavg:Algorithm",
        "fedavg_gan": "plato.algorithms.fedavg_gan:Algorithm",
        "fedavg_personalized": "plato.algorithms.fedavg_personalized:Algorithm",
        "fedavg_lora": "plato.algorithms.lora:Algorithm",
        "mlx_fedavg": "plato.algorithms.mlx_fedavg:Algorithm",
        "pfedgraph": "plato.algorithms.pfedgraph:Algorithm",
        "split_learning": "plato.algorithms.split_learning:Algorithm",
    }
)


def _resolve_algorithm_type(algorithm_config: Any) -> str:
    """Resolve algorithm type supporting framework shortcuts."""
    algo_type_obj: Any | None = getattr(algorithm_config, "type", None)
    algo_type = algo_type_obj if isinstance(algo_type_obj, str) else None

    framework_obj: Any | None = getattr(algorithm_config, "framework", "")
    framework = framework_obj if isinstance(framework_obj, str) else ""
    if (framework.lower() == "mlx" and algo_type not in (None, "mlx_fedavg")) or (
        algo_type == "mlx_fedavg" and framework and framework.lower() != "mlx"
    ):
        raise ValueError(
            "MLX algorithm type and framework must select the same backend."
        )

    if not algo_type and framework:
        if framework.lower() == "mlx":
            return "mlx_fedavg"

    if not algo_type:
        raise ValueError("Algorithm type must be specified in the configuration.")
    return algo_type


def get(trainer: Any | None = None) -> AlgorithmBase:
    """Get the algorithm with the provided type."""
    algorithm_config = Config().algorithm
    algorithm_type = _resolve_algorithm_type(algorithm_config)
    if algorithm_type == "mlx_fedavg":
        from plato.trainers.mlx import ComposableMLXTrainer, _ensure_mlx_available

        _ensure_mlx_available()
        if not isinstance(trainer, ComposableMLXTrainer):
            raise TypeError("MLX FedAvg requires a native MLX trainer.")

    algorithm = registered_algorithms.get(algorithm_type)
    if algorithm is None:
        raise ValueError(
            f"No such algorithm: {algorithm_type}. "
            f"Known algorithms: {', '.join(registered_algorithms)}"
        )
    logging.info("Algorithm: %s", algorithm_type)
    return algorithm(trainer)
