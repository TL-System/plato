"""
Optimizers for training workloads.
"""

from typing import Any

from torch import optim

from plato.config import Config


def configured_params() -> dict[str, Any]:
    """Get fresh optimizer arguments for the active run."""
    section = getattr(getattr(Config(), "parameters", None), "optimizer", None)
    return section._asdict() if section else {}


def get(model, **kwargs: Any) -> optim.Optimizer:
    """Get an optimizer with its name and parameters obtained from the configuration file."""
    registered_optimizers = {
        "Adam": optim.Adam,
        "Adadelta": optim.Adadelta,
        "Adagrad": optim.Adagrad,
        "AdamW": optim.AdamW,
        "SparseAdam": optim.SparseAdam,
        "Adamax": optim.Adamax,
        "ASGD": optim.ASGD,
        "LBFGS": optim.LBFGS,
        "NAdam": optim.NAdam,
        "RAdam": optim.RAdam,
        "RMSprop": optim.RMSprop,
        "Rprop": optim.Rprop,
        "SGD": optim.SGD,
    }

    optimizer_name = (
        kwargs["optimizer_name"]
        if "optimizer_name" in kwargs
        else Config().trainer.optimizer
    )
    if not isinstance(optimizer_name, str):
        raise TypeError("optimizer_name must be provided as a string.")
    if "optimizer_params" in kwargs:
        optimizer_params = kwargs["optimizer_params"]
    else:
        optimizer_params = configured_params()

    if not isinstance(optimizer_params, dict):
        raise TypeError(
            "optimizer_params must be provided as a mapping of keyword arguments."
        )

    # Ensure eps is a float
    if "eps" in optimizer_params:
        optimizer_params["eps"] = float(optimizer_params["eps"])

    if optimizer_name == "LARS":
        from timm.optim import Lars

        return Lars(model.parameters(), **optimizer_params)

    optimizer = registered_optimizers.get(optimizer_name)
    if optimizer is not None:
        return optimizer(model.parameters(), **optimizer_params)

    raise ValueError(f"No such optimizer: {optimizer_name}")
