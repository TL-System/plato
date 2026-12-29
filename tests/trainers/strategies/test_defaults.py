"""Behavior of the built-in strategies with configured and injected objects."""

import pytest
import torch
from torch import nn, optim
from torch.utils.data import TensorDataset

from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies import (
    AdamOptimizerStrategy,
    DefaultDataLoaderStrategy,
    DefaultLossCriterionStrategy,
    DefaultOptimizerStrategy,
    GradientAccumulationStepStrategy,
    ParameterGroupOptimizerStrategy,
    TrainingContext,
    TrainingStepStrategy,
)


@pytest.mark.parametrize(
    "key, name",
    [
        ("optimizer", "LBFGS"),
        ("loss_criterion", "MarginRankingLoss"),
        ("loss_criterion", "TripletMarginLoss"),
    ],
)
def test_config_requires_custom_step_at_startup(temp_config, key, name):
    temp_config.trainer[key] = name
    with pytest.raises(ValueError, match=rf"{name}.*training_step_strategy"):
        ComposableTrainer(model=nn.Linear(2, 2))


@pytest.mark.parametrize("loss", [nn.MarginRankingLoss(), nn.TripletMarginLoss()])
def test_injected_loss_needs_three_inputs(temp_config, loss):
    with pytest.raises(ValueError, match="training_step_strategy"):
        ComposableTrainer(
            model=nn.Linear(2, 2),
            loss_strategy=DefaultLossCriterionStrategy(loss),
            training_step_strategy=GradientAccumulationStepStrategy(2),
        )


def test_optimizer_factory_requires_closure_before_first_batch(temp_config):
    trainer = ComposableTrainer(
        model=nn.Linear(2, 2),
        optimizer_strategy=DefaultOptimizerStrategy(
            lambda model: optim.LBFGS(model.parameters())
        ),
    )
    data = TensorDataset(torch.eye(2), torch.arange(2))
    with pytest.raises(ValueError, match="LBFGS.*training_step_strategy"):
        trainer.train(data, [0, 1])
    assert trainer.current_epoch == 0


def test_custom_step_can_supply_lbfgs_closure(temp_config):
    class WithClosure(TrainingStepStrategy):
        def training_step(
            self, model, optimizer, examples, labels, loss_criterion, context
        ):
            def closure():
                optimizer.zero_grad()
                loss = loss_criterion(model(examples), labels)
                loss.backward()
                return loss

            return optimizer.step(closure)

    temp_config.trainer.optimizer = "LBFGS"
    temp_config.parameters.optimizer = temp_config.node_from_dict({"max_iter": 2})
    model = nn.Linear(2, 2)
    before = model.weight.detach().clone()
    trainer = ComposableTrainer(model=model, training_step_strategy=WithClosure())
    trainer.train(TensorDataset(torch.eye(2), torch.arange(2)), [0, 1])
    assert not torch.equal(model.weight, before)


def test_injected_strategies_override_incompatible_config(temp_config):
    temp_config.trainer.update(optimizer="LBFGS", loss_criterion="TripletMarginLoss")
    trainer = ComposableTrainer(
        model=nn.Linear(2, 2),
        optimizer_strategy=DefaultOptimizerStrategy(
            lambda model: optim.Adam(model.parameters(), lr=0.01)
        ),
        loss_strategy=DefaultLossCriterionStrategy(nn.CrossEntropyLoss()),
    )
    trainer.train(TensorDataset(torch.eye(2), torch.arange(2)), [0, 1])
    assert trainer.context.state["local_optimizer_steps"] == 1


@pytest.mark.parametrize(
    "explicit, trainer_lr, expected",
    [(0.04, 0.02, 0.04), (None, 0.02, 0.02), (None, None, 0.1)],
)
def test_optimizer_rate_fallback(temp_config, explicit, trainer_lr, expected):
    if trainer_lr is not None:
        temp_config.trainer.lr = trainer_lr

    def groups(model):
        return [{"params": [model.weight]}, {"params": [model.bias], "lr": 0.0}]

    model = nn.Linear(2, 2)
    context = TrainingContext()
    adam = AdamOptimizerStrategy(lr=explicit)
    grouped = ParameterGroupOptimizerStrategy(optim.SGD, groups, default_lr=explicit)
    adam.setup(context)
    grouped.setup(context)
    assert adam.create_optimizer(model, context).param_groups[0]["lr"] == expected
    optimizer = grouped.create_optimizer(model, context)
    assert [group["lr"] for group in optimizer.param_groups] == [expected, 0.0]


@pytest.mark.parametrize("use_optimizer_rate, expected", [(True, 0.1), (False, 0.075)])
def test_registry_rate_fallback(temp_config, use_optimizer_rate, expected):
    temp_config.trainer.lr = 0.075
    if not use_optimizer_rate:
        del temp_config.parameters.optimizer["lr"]
    optimizer = DefaultOptimizerStrategy().create_optimizer(
        nn.Linear(2, 2), TrainingContext()
    )
    assert optimizer.param_groups[0]["lr"] == expected


def test_missing_optimizer_rate_names_both_settings(temp_config):
    del temp_config.parameters.optimizer["lr"]
    with pytest.raises(ValueError, match=r"trainer\.lr.*parameters\.optimizer\.lr"):
        AdamOptimizerStrategy().setup(TrainingContext())


def test_prefetch_without_workers_and_shuffle_with_a_sampler():
    strategy = DefaultDataLoaderStrategy(
        shuffle=True, prefetch_factor=3, persistent_workers=True
    )
    data = torch.arange(6)
    sampler = torch.utils.data.SubsetRandomSampler([4, 5])
    loader = strategy.create_train_loader(data, sampler, 2, TrainingContext())
    assert loader.prefetch_factor is None
    assert not loader.persistent_workers
    assert loader.sampler is sampler
    assert sorted(next(iter(loader)).tolist()) == [4, 5]


def test_prefetch_count_reaches_workers():
    strategy = DefaultDataLoaderStrategy(num_workers=1, prefetch_factor=3)
    loader = strategy.create_train_loader(torch.arange(6), None, 2, TrainingContext())
    assert loader.prefetch_factor == 3
