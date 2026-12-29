"""Local training by optimizer steps, and optimizer state between rounds."""

import importlib
import logging
import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from plato.config import Config
from plato.samplers.iid import Sampler
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies import (
    DefaultDataLoaderStrategy,
    GradientAccumulationStepStrategy,
)
from plato.trainers.strategies.algorithms import LGFedAvgStepStrategy
from plato.trainers.strategies.base import OptimizerStrategy

OPTIONS = [{"local_steps_per_round": 2}, {"preserve_optimizer_state": True}]


class RecordedAdamW(OptimizerStrategy):
    """Record the rate of every update."""

    def __init__(self):
        self.rates = []

    def create_optimizer(self, model, context):
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        optimizer.register_step_pre_hook(
            lambda optimizer, *_: self.rates.append(optimizer.param_groups[0]["lr"])
        )
        return optimizer


class RecordedData(TensorDataset):
    """Record the order in which training reads the samples."""

    def __init__(self, size=8):
        generator = torch.Generator().manual_seed(5)
        super().__init__(
            torch.randn(size, 3, generator=generator), torch.arange(size) % 2
        )
        self.order = []

    def __getitem__(self, index):
        self.order.append(int(index))
        return super().__getitem__(index)

    def get_train_set(self):
        return self


def make_trainer(current_round=1, **options):
    """Build a trainer for client 1, as another client process would."""
    torch.manual_seed(1)
    trainer = ComposableTrainer(
        model=lambda: torch.nn.Linear(3, 2),
        optimizer_strategy=RecordedAdamW(),
        **options,
    )
    trainer.set_client_id(1)
    trainer.current_round = current_round
    return trainer


def optimizer_steps(trainer):
    return {int(state["step"]) for state in trainer.optimizer.state.values()}


@pytest.fixture
def settings(temp_config):
    Config().trainer.update(rounds=3, local_steps_per_round=3)
    return Config().trainer


@pytest.mark.parametrize("steps", [1, 3, 4, 11])
@pytest.mark.parametrize("window", [1, 3])
def test_number_of_steps_decides_not_epochs(settings, steps, window):
    """Eight samples give four batches. A window of three leaves a partial one."""
    settings.local_steps_per_round = steps
    trainer = make_trainer(
        training_step_strategy=GradientAccumulationStepStrategy(window)
    )
    trainer.train(RecordedData(), list(range(8)))
    assert optimizer_steps(trainer) == {steps}


def test_epochs_are_not_needed(settings):
    del settings["epochs"]
    trainer = make_trainer()
    trainer.train(RecordedData(), list(range(8)))
    assert optimizer_steps(trainer) == {3}


def test_empty_partition_needs_no_epochs_to_reach_a_step_budget(settings):
    del settings["epochs"]
    data = RecordedData()
    trainer = make_trainer()
    trainer.train(data, [])
    assert trainer.context.state["optimizer_updates_per_epoch"] == 0
    assert trainer.context.state["num_samples"] == 0
    assert not data.order and not optimizer_steps(trainer)


def test_nonempty_partition_without_an_update_stops_training(settings):
    trainer = make_trainer(
        data_loader_strategy=DefaultDataLoaderStrategy(drop_last=True)
    )
    with pytest.raises(ValueError, match="with 0 in this epoch"):
        trainer.train(RecordedData(1), [0])


def test_two_steps_per_batch_cannot_take_an_odd_number(settings):
    trainer = make_trainer(training_step_strategy=LGFedAvgStepStrategy(["0"], ["1"]))
    trainer.model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 2))
    with pytest.raises(ValueError, match="cannot take exactly"):
        trainer.train(RecordedData(), list(range(8)))


@pytest.mark.parametrize("preserve", [True, False])
@pytest.mark.parametrize(
    "scheduler, params, expected",
    [
        (
            "LambdaLR",
            {"warmup_steps": 5, "milestone_steps": 7, "gamma": 0.5},
            [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.1, 0.05, 0.05],
        ),
        (
            "timm",
            {"sched": "step", "decay_epochs": 4, "decay_rate": 0.5, "warmup_epochs": 0},
            [0.1] * 4 + [0.05] * 4 + [0.025],
        ),
        # The default cosine duration covers all nine steps.
        (
            "CosineAnnealingLR",
            {},
            [0.05 * (1 + math.cos(math.pi * step / 9)) for step in range(9)],
        ),
    ],
)
def test_schedule_follows_past_optimizer_steps(
    settings, preserve, scheduler, params, expected
):
    """DiLoCo and FedAvg clients must see the same rates."""
    settings.update(
        global_lr_scheduler=True,
        preserve_optimizer_state=preserve,
        lr_scheduler=scheduler,
    )
    Config().parameters.learning_rate = params
    actual = []
    for current_round in (1, 2, 3):
        trainer = make_trainer(current_round)
        trainer.train(RecordedData(), list(range(8)))
        actual += trainer.optimizer_strategy.rates
    assert actual == pytest.approx(expected)


def test_local_schedule_restarts_with_preserved_state(settings):
    settings.update(preserve_optimizer_state=True, lr_scheduler="LambdaLR")
    Config().parameters.learning_rate = {"warmup_steps": 5}
    for current_round in (1, 2):
        trainer = make_trainer(current_round)
        trainer.train(RecordedData(), list(range(8)))
        assert trainer.optimizer_strategy.rates == pytest.approx([0.0, 0.02, 0.04])


def test_schedule_in_epochs_is_refused(settings):
    settings.lr_scheduler = "LambdaLR"
    Config().parameters.learning_rate = {"warmup_steps": "3ep"}
    with pytest.raises(ValueError, match="optimizer steps"):
        make_trainer().train(RecordedData(), list(range(8)))


def test_each_round_reads_the_data_in_its_own_order(settings):
    settings.local_steps_per_round = 2
    Config().data.partition_size = 8
    Config().clients.update(total_clients=1, per_round=1)

    def order(current_round):
        data = RecordedData()
        make_trainer(current_round).train(data, Sampler(data, 1, testing=False))
        return data.order

    assert order(1) == order(1)
    assert len({tuple(order(current_round)) for current_round in (1, 2, 3)}) == 3


def test_optimizer_state_follows_the_client_across_processes(settings):
    """Two rounds in two trainers must equal one uninterrupted round."""
    settings.update(batch_size=8, preserve_optimizer_state=True)
    first = make_trainer(1)
    first.train(RecordedData(), list(range(8)))
    second = make_trainer(2)
    second.model.load_state_dict(first.model.state_dict())
    second.train(RecordedData(), list(range(8)))
    assert optimizer_steps(second) == {6}

    other = make_trainer(2)
    other.set_client_id(2)
    other.train(RecordedData(), list(range(8)))
    assert optimizer_steps(other) == {3}

    settings.update(local_steps_per_round=6, preserve_optimizer_state=False)
    whole = make_trainer(1)
    whole.train(RecordedData(), list(range(8)))
    torch.testing.assert_close(second.model.state_dict(), whole.model.state_dict())


def test_missing_state_and_repeated_round_start_fresh(settings, caplog):
    settings.preserve_optimizer_state = True
    caplog.set_level(logging.INFO)
    make_trainer(2).train(RecordedData(), list(range(8)))
    assert "Found no optimizer state before round 2" in caplog.text
    retry = make_trainer(2)
    retry.train(RecordedData(), list(range(8)))
    assert optimizer_steps(retry) == {3}


@pytest.mark.parametrize("steps", [0, -1, 2.0, True, "5"])
def test_refuse_invalid_number_of_steps(settings, steps):
    settings.local_steps_per_round = steps
    with pytest.raises(ValueError, match="positive integer"):
        make_trainer()


@pytest.mark.parametrize(
    "module, name",
    [
        ("diff_privacy", "Trainer"),
        ("gan", "Trainer"),
        ("split_learning", "Trainer"),
        ("self_supervised_learning", "Trainer"),
        ("mlx", "ComposableMLXTrainer"),
    ],
)
@pytest.mark.parametrize("option", OPTIONS)
def test_trainers_that_ignore_local_steps_refuse_them(
    temp_config, module, name, option
):
    Config().trainer.update(option)
    # A base installation has no Opacus.
    trainers = pytest.importorskip(f"plato.trainers.{module}", exc_type=ImportError)
    trainer_class = getattr(trainers, name)
    # Construction needs optional packages. Every trainer starts with this check.
    trainer = object.__new__(trainer_class)
    with pytest.raises(ValueError, match="does not support"):
        trainer._check_local_steps()


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("section", ["server", "algorithm"])
@pytest.mark.parametrize(
    "server_type",
    ["fedavg_personalized", "fedavg_cross_silo", "fedavg_gan", "split_learning"],
)
def test_other_server_types_are_refused(temp_config, server_type, section, option):
    Config().trainer.update(option)
    getattr(Config(), section).type = server_type
    with pytest.raises(ValueError, match=f"server type {server_type} does not support"):
        make_trainer()


def test_sleep_simulation_is_refused(settings):
    Config().clients.sleep_simulation = True
    with pytest.raises(ValueError, match="sleep_simulation does not support"):
        make_trainer()


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("server_type", ["fedavg", "fedavg_lora", "diloco"])
def test_supported_server_types_start(temp_config, server_type, option):
    Config().trainer.update(option)
    # The server type decides, not the algorithm type.
    Config().algorithm.type = "fedavg_personalized"
    Config().server.type = server_type
    make_trainer()


def test_fednova_refuses_local_steps(settings, monkeypatch):
    root = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(root / "examples/server_aggregation/fednova")
    server = importlib.import_module("fednova_server").Server
    with pytest.raises(ValueError, match="FedNova does not support"):
        server()
