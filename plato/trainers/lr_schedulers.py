"""Build learning rate schedules expressed in completed epochs.

With `trainer.local_steps_per_round`, they count optimizer steps instead.
"""

import bisect
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

from timm import scheduler
from torch import optim

from plato.config import Config


def _epoch(value: int | str) -> int:
    token = str(value).strip().removesuffix("ep")
    if not token.isdecimal():
        raise ValueError(f"Expected a nonnegative epoch count, got {value!r}.")
    return int(token)


def _milestones(value: int | str) -> list[int]:
    return sorted(_epoch(part) for part in str(value).split(","))


def round_length(trainer: Any) -> int:
    """Return how far a schedule advances in one communication round."""
    return trainer.get("local_steps_per_round") or trainer["epochs"]


def _duration(config: dict | None) -> int:
    trainer = config if config is not None else Config().trainer
    rounds = trainer["rounds"] if trainer.get("global_lr_scheduler") else 1
    return round_length(trainer) * rounds


def _lr_lambda(params: dict) -> Callable[[int], float]:
    milestones = (
        _milestones(params["milestone_steps"]) if "milestone_steps" in params else []
    )
    gamma = params["gamma"] if milestones else 1.0
    warmup = _epoch(params.get("warmup_steps", 0))

    def factor(epoch: int) -> float:
        ramp = epoch / warmup if epoch < warmup else 1.0
        return ramp * gamma ** bisect.bisect_right(milestones, epoch)

    return factor


def get(
    optimizer: optim.Optimizer, iterations_per_epoch: int | None = None, **kwargs: Any
) -> Any:
    """Create a scheduler. Loader lengths supplied by older callers are ignored."""
    registered_schedulers = {
        "CosineAnnealingLR": optim.lr_scheduler.CosineAnnealingLR,
        "LambdaLR": optim.lr_scheduler.LambdaLR,
        "MultiStepLR": optim.lr_scheduler.MultiStepLR,
        "StepLR": optim.lr_scheduler.StepLR,
        "ReduceLROnPlateau": optim.lr_scheduler.ReduceLROnPlateau,
        "ConstantLR": optim.lr_scheduler.ConstantLR,
        "LinearLR": optim.lr_scheduler.LinearLR,
        "ExponentialLR": optim.lr_scheduler.ExponentialLR,
        "CyclicLR": optim.lr_scheduler.CyclicLR,
        "CosineAnnealingWarmRestarts": optim.lr_scheduler.CosineAnnealingWarmRestarts,
    }

    spec = (
        kwargs["lr_scheduler"]
        if "lr_scheduler" in kwargs
        else Config().trainer.lr_scheduler
    )
    if not isinstance(spec, str):
        raise TypeError("lr_scheduler must be specified as a string identifier.")
    params = (
        kwargs["lr_params"]
        if "lr_params" in kwargs
        else getattr(Config().parameters, "learning_rate", {})
    )
    if not isinstance(params, dict):
        raise TypeError("lr_params must be provided as a mapping of keyword arguments.")

    trainer_config = kwargs.get("trainer_config")
    if (trainer_config or {}).get("local_steps_per_round") and any(
        "ep" in str(params.get(key)) for key in ("warmup_steps", "milestone_steps")
    ):
        raise ValueError(
            "With trainer.local_steps_per_round, schedules count optimizer steps. "
            "Give warmup_steps and milestone_steps as plain numbers of steps."
        )
    if spec == "timm":
        if params.get("sched_on_updates") or not params.get("t_in_epochs", True):
            raise ValueError("timm schedules must use epochs.")
        if "sched" not in params:
            raise ValueError("timm requires parameters.learning_rate.sched.")
        args = SimpleNamespace(**params)
        args.epochs = _duration(trainer_config)
        options = scheduler.scheduler_kwargs(args, decreasing_metric=True)
        if args.sched == "multistep":
            # timm compares milestones against t + 1 instead of completed epochs.
            options["decay_milestones"] = [
                epoch + 1 for epoch in options["decay_milestones"]
            ]
        result, _ = scheduler.create_scheduler_v2(optimizer, **options)
        if result is None:
            raise ValueError(f"Unknown timm learning rate scheduler {args.sched!r}.")
        return result

    names = [name.strip() for name in spec.split(",")]
    wrapper = names.pop(0) if names[0] in ("ChainedScheduler", "SequentialLR") else None
    if wrapper is None and len(names) != 1:
        raise ValueError(f"Expected one learning rate scheduler, got {spec!r}.")

    schedules = []
    for name in names:
        if name not in registered_schedulers:
            raise ValueError(f"Unknown learning rate scheduler {name!r}.")
        constructor = cast(Callable[..., Any], registered_schedulers[name])
        options = dict(params)
        if name == "CosineAnnealingLR":
            options = {k: params[k] for k in ("T_max", "eta_min") if k in params}
            if "T_max" not in options:
                options["T_max"] = _duration(trainer_config)
        elif name == "LambdaLR":
            options = {"lr_lambda": _lr_lambda(params)}
        elif name == "MultiStepLR":
            options["milestones"] = _milestones(options.pop("milestone_steps"))
        schedules.append(constructor(optimizer, **options))

    if wrapper == "ChainedScheduler":
        return optim.lr_scheduler.ChainedScheduler(schedules)
    if wrapper == "SequentialLR":
        milestones = getattr(Config().trainer, "lr_sequential_milestones", 2)
        return optim.lr_scheduler.SequentialLR(
            optimizer, schedules, _milestones(milestones)
        )
    return schedules[0]
