"""Select a model constructor or a name-aware model factory."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, cast

from plato.config import Config
from plato.registry import Registry

if TYPE_CHECKING:
    from torch import nn


class _ModelFactory(Protocol):
    @staticmethod
    def get(model_name: str, **kwargs: Any) -> nn.Module: ...


registered_models: Registry[Callable[..., nn.Module]] = Registry(
    {
        "lenet5": "plato.models.lenet5:Model",
        "dcgan": "plato.models.dcgan:Model",
        "multilayer": "plato.models.multilayer:Model",
    }
)

registered_factories: Registry[_ModelFactory] = Registry(
    {
        "resnet": "plato.models.resnet:Model",
        "vgg": "plato.models.vgg:Model",
        "cnn_encoder": "plato.models.cnn_encoder:Model",
        "general_multilayer": "plato.models.general_multilayer:Model",
        "torchvision": "plato.models.torchvision:Model",
        "huggingface": "plato.models.huggingface:Model",
    }
)

registered_mlx_models: Registry[Callable[..., Any]] = Registry(
    {
        "mlx_lenet5": "plato.models.mlx.lenet5:Model",
    }
)


class ModelKwargs(TypedDict, total=False):
    model_name: str
    model_type: str
    model_params: dict[str, Any]


def get(**kwargs: Any) -> Any:
    """Get the model with the provided name."""
    config = Config()

    # Get model name
    model_name: str = ""
    if "model_name" in kwargs:
        model_name = cast(str, kwargs["model_name"])
    elif hasattr(config, "trainer"):
        trainer = getattr(config, "trainer")
        if hasattr(trainer, "model_name"):
            model_name = getattr(trainer, "model_name")

    # Get model type
    model_type: str = ""
    if "model_type" in kwargs:
        model_type = cast(str, kwargs["model_type"])
    elif hasattr(config, "trainer"):
        trainer = getattr(config, "trainer")
        if hasattr(trainer, "model_type"):
            model_type = getattr(trainer, "model_type")

    # Get model framework (optional)
    model_framework: str = ""
    if "model_framework" in kwargs:
        model_framework = cast(str, kwargs["model_framework"])
    elif hasattr(config, "trainer"):
        trainer = getattr(config, "trainer")
        if hasattr(trainer, "model_framework"):
            model_framework = getattr(trainer, "model_framework")

    if not model_framework and hasattr(config, "parameters"):
        parameters = getattr(config, "parameters")
        if hasattr(parameters, "model") and hasattr(parameters.model, "_asdict"):
            model_dict = parameters.model._asdict()
            model_framework = model_dict.get("framework", "")

    # If model_type is still empty, derive it from model_name
    if not model_type and model_name:
        model_type = model_name.split("_")[0]

    # Get model parameters
    model_params: dict[str, Any] = {}
    if "model_params" in kwargs:
        model_params = cast(dict[str, Any], kwargs["model_params"])
    elif hasattr(config, "parameters"):
        parameters = getattr(config, "parameters")
        if hasattr(parameters, "model"):
            model = getattr(parameters, "model")
            if hasattr(model, "_asdict"):
                model_params = model._asdict()

    safe_params = {k: v for k, v in model_params.items() if k != "framework"}

    framework = model_framework.lower()
    mlx_name = model_name.lower().startswith("mlx_")
    if framework == "mlx" or mlx_name:
        if framework and framework != "mlx":
            raise ValueError("MLX model name conflicts with the requested framework.")
        parameter_framework = str(model_params.get("framework", "mlx")).lower()
        if parameter_framework != "mlx":
            raise ValueError(
                "MLX model selection conflicts with parameters.model.framework."
            )
        candidate_keys = []
        if model_type:
            candidate_keys.append(f"mlx_{model_type}")
            candidate_keys.append(model_type)
        if model_name:
            candidate_keys.append(model_name)
        for key in candidate_keys:
            key_lower = key.lower()
            if key_lower in registered_mlx_models:
                factory = registered_mlx_models[key_lower]
                from plato.trainers.mlx import _resolve_device, _rng_scope, mx

                with (
                    mx.stream(_resolve_device()),
                    _rng_scope(getattr(config.trainer, "model_seed", None)),
                ):
                    model = factory(**safe_params)
                    mx.eval(model.state)
                    return model
        raise ValueError(
            f"No native MLX model registered for: {model_name}. "
            f"Known models: {', '.join(registered_mlx_models)}"
        )
    if model_type in registered_models:
        registered_model = registered_models[model_type]
        return registered_model(**safe_params)

    if model_type in registered_factories:
        return registered_factories[model_type].get(
            model_name=model_name, **model_params
        )

    known = [*registered_models, *registered_factories]
    raise ValueError(
        f"No such model: {model_name} (model_type: {model_type}). "
        f"Known models: {', '.join(known)}"
    )
