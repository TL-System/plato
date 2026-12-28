"""DiLoCo's outer optimizer, its startup checks and its checkpoint."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from plato.algorithms.fedavg import Algorithm
from plato.config import Config
from plato.servers.strategies.aggregation import (
    DiLoCoAggregationStrategy,
    FedAvgAggregationStrategy,
)
from plato.servers.strategies.base import ServerContext


def make_model():
    """Combine trainable and frozen parameters with float and integer buffers."""
    torch.manual_seed(3)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
    model[1].bias.requires_grad_(False)
    return model


def make_context(model) -> Any:
    context: Any = ServerContext()
    trainer: Any = SimpleNamespace(model=model, require_model=lambda: model)
    context.trainer = trainer
    context.algorithm = Algorithm(trainer)
    return context


def client_round(algorithm, samples=(1, 3)):
    """Return the reports and weights of clients that moved every tensor."""
    updates = [
        SimpleNamespace(client_id=i, report=SimpleNamespace(num_samples=count))
        for i, count in enumerate(samples, 1)
    ]
    weights = [
        {
            name: value + torch.randn_like(value)
            if value.is_floating_point()
            else value + 4
            for name, value in algorithm.extract_weights().items()
        }
        for _ in updates
    ]
    return updates, weights


def run_round(strategy, context, updates, weights):
    algorithm: Any = context.algorithm
    deltas = algorithm.compute_weight_deltas(algorithm.extract_weights(), weights)
    change = asyncio.run(strategy.aggregate_deltas(updates, deltas, context))
    algorithm.load_weights(algorithm.update_weights(change))


@pytest.mark.parametrize(
    "outer_optimizer, options",
    [
        ("sgd", {}),
        ("sgdm", {"momentum": 0.9}),
        ("nesterov", {"momentum": 0.9, "nesterov": True}),
    ],
)
def test_outer_optimizer_follows_torch_sgd(outer_optimizer, options):
    model = make_model()
    context = make_context(model)
    oracle = {
        n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad
    }
    optimizer = torch.optim.SGD(oracle.values(), lr=0.7, **options)
    strategy = DiLoCoAggregationStrategy(outer_optimizer=outer_optimizer)

    for _ in range(4):
        before = context.algorithm.extract_weights()
        updates, weights = client_round(context.algorithm)
        average = {n: (weights[0][n] + weights[1][n]) / 2 for n in before}
        for name, value in oracle.items():
            value.grad = before[name] - average[name]
        optimizer.step()
        run_round(strategy, context, updates, weights)

        after = context.algorithm.extract_weights()
        for name, value in after.items():
            expected = oracle[name] if name in oracle else average[name]
            torch.testing.assert_close(value, expected.to(value.dtype))
    assert set(strategy.momentum) == (set(oracle) if options else set())


@pytest.mark.parametrize("weighting", ["num_samples", "uniform"])
def test_outer_sgd_with_rate_one_is_federated_averaging(weighting):
    context = make_context(make_model())
    updates, weights = client_round(context.algorithm)
    strategy = DiLoCoAggregationStrategy(
        outer_optimizer="sgd", outer_learning_rate=1.0, aggregation_weighting=weighting
    )
    baseline = context.algorithm.extract_weights()
    run_round(strategy, context, updates, weights)

    if weighting == "uniform":
        for update in updates:
            update.report.num_samples = 1
    expected = asyncio.run(
        FedAvgAggregationStrategy().aggregate_weights(
            updates, baseline, weights, context
        )
    )
    assert expected is not None
    for name, value in context.algorithm.extract_weights().items():
        torch.testing.assert_close(value, expected[name])


def test_outer_optimizer_can_include_floating_buffers():
    context = make_context(make_model())
    strategy = DiLoCoAggregationStrategy(apply_outer_optimizer_to="all_floating")
    run_round(strategy, context, *client_round(context.algorithm))
    assert "1.running_mean" in strategy.momentum
    assert "1.num_batches_tracked" not in strategy.momentum


def test_outer_optimizer_reaches_lora_adapters():
    """PEFT sends adapters under other names than named_parameters() returns."""
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from plato.algorithms.lora import Algorithm as LoraAlgorithm

    config = transformers.GPT2Config(
        vocab_size=16, n_positions=8, n_embd=8, n_layer=1, n_head=1
    )
    model = peft.get_peft_model(
        transformers.GPT2LMHeadModel(config),
        peft.LoraConfig(task_type="CAUSAL_LM", r=2, fan_in_fan_out=True),
    )
    context = make_context(model)
    context.algorithm = LoraAlgorithm(context.trainer)
    strategy = DiLoCoAggregationStrategy()
    adapters = set(context.algorithm.extract_weights())
    assert adapters
    run_round(strategy, context, *client_round(context.algorithm))
    assert set(strategy.momentum) == adapters


@pytest.mark.parametrize(
    "option",
    [
        {"outer_optimizer": "adam"},
        {"outer_learning_rate": 0},
        {"outer_momentum": 1.0},
        {"aggregation_weighting": "loss"},
        {"apply_outer_optimizer_to": "buffers"},
    ],
)
def test_refuse_invalid_outer_settings(option):
    with pytest.raises(ValueError, match=next(iter(option))):
        DiLoCoAggregationStrategy(**option)


def make_server(**kwargs) -> Any:
    from plato.servers import registry
    from plato.trainers.composable import ComposableTrainer

    Config().server.type = "diloco"
    Config().trainer.local_steps_per_round = 2
    for section, values in kwargs.items():
        getattr(Config(), section).update(values)
    return registry.get(model=lambda: torch.nn.Linear(2, 1), trainer=ComposableTrainer)


@pytest.mark.parametrize(
    "settings, reason",
    [
        ({"clients": {"per_round": 1}}, "clients.per_round"),
        ({"server": {"synchronous": False}}, "asynchronous"),
        ({"trainer": {"local_steps_per_round": None}}, "local_steps_per_round"),
        ({"server": {"diloco": {"momentum": 0.9}}}, "momentum"),
    ],
)
def test_server_refuses_settings_that_break_diloco(temp_config, settings, reason):
    with pytest.raises((ValueError, TypeError), match=reason):
        make_server(**settings)


def test_resumed_server_continues_with_the_outer_momentum(temp_config):
    settings = {"server": {"do_test": False, "diloco": {"outer_momentum": 0.5}}}
    server = make_server(**settings)
    server.configure()
    assert server.outer.outer_momentum == 0.5
    server.outer.momentum = {"weight": torch.tensor([[1.0, 2.0]])}
    server.current_round = 3
    server.save_to_checkpoint()
    server.outer.momentum = {}
    server.current_round = 4

    resumed = make_server(**settings)
    resumed.configure()
    resumed._resume_from_checkpoint()
    assert resumed.current_round == 3
    torch.testing.assert_close(
        resumed.outer.momentum, {"weight": torch.tensor([[1.0, 2.0]])}
    )
