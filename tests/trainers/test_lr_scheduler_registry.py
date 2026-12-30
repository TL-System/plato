"""Tests for the learning rate scheduler registry and applied epoch rates."""

import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from plato.callbacks.trainer import TrainerCallback
from plato.config import TomlConfigLoader
from plato.trainers import lr_schedulers
from plato.trainers.basic import TrainerWithTimmScheduler
from plato.trainers.composable import ComposableTrainer
from plato.trainers.split_learning import Trainer as SplitTrainer
from plato.trainers.strategies import (
    GradientAccumulationStepStrategy,
    ReduceLROnPlateauSchedulerStrategy,
)
from plato.trainers.strategies.base import LossCriterionStrategy
from tests.integration.utils import build_minimal_config, configure_environment


def _build_optimizer(lr: float = 0.1):
    model = torch.nn.Linear(2, 2)
    return torch.optim.SGD(model.parameters(), lr=lr)


def _current_lr(optimizer):
    return optimizer.param_groups[0]["lr"]


def test_cosine_schedule_without_parameters():
    config = build_minimal_config()
    del config["parameters"]
    config["trainer"].update(lr_scheduler="CosineAnnealingLR", epochs=2)
    with configure_environment(config):
        optimizer = _build_optimizer(lr=0.1)
        scheduler = lr_schedulers.get(optimizer)
        optimizer.step()
        scheduler.step()
        assert _current_lr(optimizer) == pytest.approx(0.05)


def test_step_lr_scheduler_decays_at_step():
    """StepLR should decay after the configured number of steps."""
    optimizer = _build_optimizer(lr=0.1)
    scheduler = lr_schedulers.get(
        optimizer,
        lr_scheduler="StepLR",
        lr_params={"step_size": 5, "gamma": 0.5},
    )

    for _ in range(5):
        optimizer.step()
        scheduler.step()

    assert _current_lr(optimizer) == pytest.approx(0.05)

    for _ in range(5):
        optimizer.step()
        scheduler.step()

    assert _current_lr(optimizer) == pytest.approx(0.025)


def test_multi_step_scheduler_applies_milestones():
    """MultiStepLR should drop at each milestone."""
    optimizer = _build_optimizer(lr=0.2)
    scheduler = lr_schedulers.get(
        optimizer,
        lr_scheduler="MultiStepLR",
        lr_params={"gamma": 0.1, "milestone_steps": "2ep,4ep"},
    )

    for step in range(10):
        optimizer.step()
        scheduler.step()
        if step == 1:
            assert _current_lr(optimizer) == pytest.approx(0.02)
        if step == 3:
            assert _current_lr(optimizer) == pytest.approx(0.002)


def test_lambda_scheduler_supports_linear_warmup():
    """LambdaLR should ramp up during warmup epochs, independent of batches."""
    optimizer = _build_optimizer(lr=0.08)
    scheduler = lr_schedulers.get(
        optimizer,
        lr_scheduler="LambdaLR",
        lr_params={"gamma": 1.0, "warmup_steps": "3ep"},
    )

    # The warmup schedule should scale lr linearly until reaching base lr.
    optimizer.step()
    scheduler.step()
    assert _current_lr(optimizer) == pytest.approx(0.08 / 3)

    optimizer.step()
    scheduler.step()
    assert _current_lr(optimizer) == pytest.approx(2 * 0.08 / 3)

    optimizer.step()
    scheduler.step()
    assert _current_lr(optimizer) == pytest.approx(0.08)

    # Subsequent steps should keep the base lr (gamma=1.0).
    for _ in range(5):
        optimizer.step()
        scheduler.step()
    assert _current_lr(optimizer) == pytest.approx(0.08)


def _applied_rates(config, name, params, global_schedule):
    config.trainer.update(
        rounds=3, epochs=2, lr_scheduler=name, global_lr_scheduler=global_schedule
    )
    config.parameters.learning_rate = config.node_from_dict(params)
    run = {**config.trainer._asdict(), "run_id": "rates"}
    data = TensorDataset(torch.ones(4, 2), torch.arange(4) % 2)
    rates = []

    class Recorder(TrainerCallback):
        def on_train_step_start(self, trainer, config, batch, **kwargs):
            rates.append(_current_lr(trainer.optimizer))

    cls = TrainerWithTimmScheduler if name == "timm" else ComposableTrainer
    for round_id in (1, 2, 3):
        # The last round must also work for a new client or a resumed run.
        if round_id in (1, 3):
            trainer = cls(model=torch.nn.Linear(2, 2), callbacks=[Recorder()])
        trainer.current_round = round_id
        trainer.train_model(run, data, list(range(4)))
    return rates


@pytest.mark.parametrize("global_schedule", [False, True])
@pytest.mark.parametrize(
    "name,params,factors",
    [
        ("StepLR", {"step_size": 2, "gamma": 0.5}, [1, 1, 0.5, 0.5, 0.25, 0.25]),
        (
            "MultiStepLR",
            {"milestone_steps": "1, 4ep", "gamma": 0.5},
            [1, 0.5, 0.5, 0.5, 0.25, 0.25],
        ),
        (
            "LambdaLR",
            {"milestone_steps": "1ep,4ep", "gamma": 0.5},
            [1, 0.5, 0.5, 0.5, 0.25, 0.25],
        ),
        ("LambdaLR", {"warmup_steps": "2ep"}, [0, 0.5, 1, 1, 1, 1]),
        (
            "ConstantLR",
            {"factor": 0.5, "total_iters": 3},
            [0.5, 0.5, 0.5, 1, 1, 1],
        ),
        (
            "LinearLR",
            {"start_factor": 0.25, "total_iters": 3},
            [0.25, 0.5, 0.75, 1, 1, 1],
        ),
        ("ExponentialLR", {"gamma": 0.5}, [0.5**i for i in range(6)]),
        (
            "ChainedScheduler,ExponentialLR,ExponentialLR",
            {"gamma": 0.5},
            [0.25**i for i in range(6)],
        ),
        (
            "SequentialLR,ConstantLR,LinearLR",
            {"total_iters": 2},
            [1 / 3, 1 / 3, 1 / 3, 2 / 3, 1, 1],
        ),
        (
            "SequentialLR,LinearLR,CosineAnnealingLR",
            {"start_factor": 0.5, "total_iters": 2},
            [0.5, 0.75, 1, (1 + math.cos(math.pi / 6)) / 2, 0.75, 0.5],
        ),
        (
            "CyclicLR",
            {"base_lr": 0.05, "max_lr": 0.1, "step_size_up": 2},
            [0.5, 0.75, 1, 0.75, 0.5, 0.75],
        ),
        (
            "CosineAnnealingWarmRestarts",
            {"T_0": 2},
            [1, 0.5, 1, 0.5, 1, 0.5],
        ),
        ("CosineAnnealingLR", {}, None),
        ("CosineAnnealingLR", {"T_max": 8, "eta_min": 0.01}, None),
        ("timm", {"sched": "cosine", "warmup_epochs": 0}, None),
        (
            "timm",
            {
                "sched": "multistep",
                "warmup_epochs": 0,
                "decay_milestones": [2, 4],
                "decay_rate": 0.5,
            },
            [1, 1, 0.5, 0.5, 0.25, 0.25],
        ),
    ],
)
def test_applied_rates_by_completed_epoch(
    temp_config, global_schedule, name, params, factors
):
    actual = _applied_rates(temp_config, name, params, global_schedule)
    if factors is None:
        duration = params.get("T_max", 6 if global_schedule else 2)
        floor = params.get("eta_min", 0)
        expected = [
            floor + (0.1 - floor) * (1 + math.cos(math.pi * epoch / duration)) / 2
            for epoch in range(6)
        ]
    else:
        expected = [0.1 * factor for factor in factors]
    if not global_schedule:
        expected = expected[:2] * 3
    assert actual == pytest.approx([rate for rate in expected for _ in range(2)])


def test_local_timm_schedule_starts_at_epoch_zero(temp_config):
    rates = _applied_rates(
        temp_config, "timm", {"sched": "tanh", "warmup_epochs": 0}, False
    )
    first_rate = 0.1 * (1 - math.tanh(-7)) / 2
    assert rates[::4] == pytest.approx([first_rate] * 3, abs=1e-10)


def test_split_learning_does_not_count_batch_exchanges_as_epochs():
    class ServerHead(torch.nn.Linear):
        def forward_from(self, inputs):
            return self(inputs)

    path = Path("configs/CIFAR10/split_learning_resnet18.toml")
    with configure_environment(TomlConfigLoader(path).load()) as cfg:
        trainer = SplitTrainer(model=ServerHead(2, 2))
        # Even if the server forwards the exchange number, only one batch ran.
        trainer.current_round = 121
        data = TensorDataset(torch.eye(2), torch.arange(2))
        trainer.train_model({**cfg.trainer, "run_id": "split"}, data, [0, 1])
        assert _current_lr(trainer.optimizer) == cfg.parameters.optimizer.lr


@pytest.mark.parametrize(
    "name,params,reason",
    [
        ("LambdaLR", {"warmup_steps": "3it"}, "epoch"),
        ("MultiStepLR", {"milestone_steps": "2ep1it", "gamma": 0.1}, "epoch"),
        ("timm", {"sched": "cosine", "sched_on_updates": True}, "epoch"),
        ("ReduceLROnPlateau", {}, "global_lr_scheduler"),
        ("timm", {"sched": "plateau"}, "global_lr_scheduler"),
        ("UnknownLR", {}, "UnknownLR"),
        ("timm", {"sched": "unknown"}, "unknown"),
    ],
)
def test_refuse_incompatible_schedules(temp_config, name, params, reason):
    with pytest.raises(ValueError, match=reason):
        _applied_rates(temp_config, name, params, True)


class GivenLosses(LossCriterionStrategy):
    """Return one given loss after the other."""

    def __init__(self, losses):
        self.losses = iter(losses)

    def compute_loss(self, outputs, labels, context):
        return 0 * outputs.sum() + next(self.losses)


def _plateau_rates(
    config, losses, *, strategy=None, name="ReduceLROnPlateau", **options
):
    """Train on batches of two rows and one row, and return the rate of each batch."""
    config.trainer.update(batch_size=2, epochs=3, lr_scheduler=name, **options)
    params = {"patience": 0, "factor": 0.5}
    if name == "timm":
        params = {"sched": "plateau", "patience_epochs": 0, "decay_rate": 0.5}
        params["warmup_epochs"] = 0
    config.parameters.learning_rate = config.node_from_dict(params)
    config.parameters.optimizer = config.node_from_dict({"lr": 0.1})
    rates = []

    class Recorder(TrainerCallback):
        def on_train_step_start(self, trainer, config, batch, **kwargs):
            rates.append(_current_lr(trainer.optimizer))

    trainer = ComposableTrainer(
        model=torch.nn.Linear(2, 2),
        callbacks=[Recorder()],
        loss_strategy=GivenLosses(losses),
        lr_scheduler_strategy=strategy,
        training_step_strategy=GradientAccumulationStepStrategy(
            2 if "local_steps_per_round" in options else 1
        ),
    )
    data = TensorDataset(torch.ones(3, 2), torch.tensor([0, 1, 0]))
    trainer.train(data, [0, 1, 2])
    return rates


@pytest.mark.parametrize(
    "name, strategy",
    [
        ("ReduceLROnPlateau", None),
        (
            "ReduceLROnPlateau",
            ReduceLROnPlateauSchedulerStrategy(patience=0, factor=0.5),
        ),
        ("timm", None),
    ],
)
def test_plateau_follows_the_mean_loss_of_each_epoch(temp_config, name, strategy):
    # The means are 2, 1.3 and 1. The loss of the last row alone rises.
    falling = [3.0, 0.0, 1.5, 1.0, 0.5, 2.0]
    rates = _plateau_rates(temp_config, falling, name=name, strategy=strategy)
    assert rates == pytest.approx([0.1] * 6)
    # The means are 1, 1.3 and 2. The loss of the last row alone falls.
    rising = [0.5, 2.0, 1.5, 1.0, 3.0, 0.0]
    rates = _plateau_rates(temp_config, rising, name=name, strategy=strategy)
    assert rates == pytest.approx([0.1, 0.1, 0.1, 0.1, 0.05, 0.05])


def test_plateau_in_steps_follows_the_mean_loss_of_each_step(temp_config):
    # One update for the two batches of an epoch, with the means 1.5, 1.25, 1.
    losses = [3.0, 0.0, 1.5, 1.0, 0.0, 2.0]
    rates = _plateau_rates(temp_config, losses, local_steps_per_round=3)
    assert rates == pytest.approx([0.1] * 6)
