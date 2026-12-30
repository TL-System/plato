"""The trainer names the score that is logged, reported and compared."""

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from plato.config import TomlConfigLoader
from plato.servers import fedavg, fedavg_cs
from plato.trainers.composable import ComposableTrainer
from plato.trainers.gan import GANTestingStrategy
from plato.trainers.huggingface import HuggingFaceTestingStrategy
from plato.trainers.mlx import MLXTestingStrategy
from plato.trainers.strategies.base import TestingStrategy


class Reward(TestingStrategy):
    metric = "reward"

    def test_model(self, model, config, testset, sampler, context):
        return -1.0


def server_with(strategy, server_type=fedavg.Server):
    server = server_type()
    trainer = ComposableTrainer(model=torch.nn.Linear(1, 1))
    if strategy is not None:
        trainer.testing_strategy = strategy
    server.trainer = trainer
    return server


def test_shipped_targets_match_the_testing_strategy():
    root = Path(__file__).resolve().parents[2]
    strategies = {
        "gan": GANTestingStrategy,
        "HuggingFace": HuggingFaceTestingStrategy,
        "mlx": MLXTestingStrategy,
    }
    paths = [*root.glob("configs/**/*.toml"), *root.glob("examples/**/*.toml")]
    for path in [*paths, root / "tests/config.toml"]:
        config = TomlConfigLoader(path).load()
        if "clients" not in config:
            continue
        # Use the strategy class so the check needs no datasets or pretrained weights.
        settings = config["trainer"]
        strategy = strategies.get(settings.get("type"), TestingStrategy)
        try:
            fedavg.check_target(settings, strategy.metric)
        except ValueError as error:
            pytest.fail(f"{path}: {error}")


@pytest.mark.parametrize("silos", [False, True])
def test_perplexity_measured_only_on_clients(temp_config, caplog, silos):
    temp_config.server.do_test = False
    temp_config.clients.do_test = True
    if silos:
        temp_config.algorithm.update(cross_silo=True, total_silos=2, local_rounds=1)
    server = server_with(
        HuggingFaceTestingStrategy(), fedavg_cs.Server if silos else fedavg.Server
    )
    server.updates = [
        SimpleNamespace(
            report=SimpleNamespace(
                num_samples=n, accuracy=score, average_accuracy=score
            )
        )
        for n, score in [(2, 270.81777), (3, 270.20597)]
    ]
    with caplog.at_level("INFO"):
        server.configure()
        asyncio.run(server._evaluate_model())
    assert server.accuracy == pytest.approx(270.45069)
    assert "Average client perplexity: 270.45" in caplog.text
    assert "27045.07%" not in caplog.text


def test_edge_and_central_server_use_the_same_signed_score(temp_config, caplog):
    temp_config.algorithm.update(cross_silo=True, total_silos=1, local_rounds=2)
    temp_config.server.update(edge_do_test=True, do_test=False)
    temp_config.trainer.target_reward = -1
    central = server_with(Reward(), fedavg_cs.Server)
    temp_config.args.id, temp_config.args.port = 3, 8241
    edge = server_with(Reward(), fedavg_cs.Server)
    with caplog.at_level("INFO"):
        edge.current_round = 2
        asyncio.run(edge._evaluate_model())
        assert edge.trainer.context.current_round == 2
        temp_config.args.id = temp_config.args.port = None
        report = SimpleNamespace(num_samples=3, accuracy=edge.accuracy)
        central.updates = [SimpleNamespace(report=report)]
        asyncio.run(central._evaluate_model())
    assert "Global model reward: -1.00" in caplog.text
    assert "Average client reward: -1.00" in caplog.text
    assert central._reached_target(central.accuracy) == "target_reward"


@pytest.mark.parametrize(
    "strategy, name, target, miss, expected",
    [
        (None, "target_accuracy", 0, -0.1, "accuracy >= 0.00%"),
        (Reward(), "target_reward", -1, -2, "reward >= -1.00"),
        (HuggingFaceTestingStrategy(), "target_perplexity", 4, 5, "perplexity <= 4.00"),
        (GANTestingStrategy, "target_fid", 0, 2, "fid <= 0.00"),
    ],
)
def test_direction_and_inclusive_target(
    temp_config, caplog, strategy, name, target, miss, expected
):
    temp_config.server.do_test = False
    temp_config.trainer[name] = target
    server = server_with(strategy)
    with caplog.at_level("INFO"):
        server.configure()
    assert server._reached_target(target) == name
    assert server._reached_target(miss) is None
    assert server._reached_target(math.nan) is None
    assert expected in caplog.text


@pytest.mark.parametrize("also_correct", [False, True])
def test_refuses_another_metrics_target_at_startup(temp_config, also_correct):
    temp_config.server.do_test = False
    temp_config.trainer.target_accuracy = 0
    if also_correct:
        temp_config.trainer.target_reward = -1
    with pytest.raises(ValueError) as error:
        server_with(Reward()).configure()
    assert "target_accuracy" in str(error.value) and "target_reward" in str(error.value)


def test_only_run_targets_count(temp_config):
    temp_config.server.do_test = False
    temp_config.trainer.update(
        target_reward=None, target_accuracy_std=0.1, target_perplexity_std=0.5
    )
    temp_config.algorithm.update(target_eval=True, target_cls=2, target_cls_idx=0)
    server = server_with(Reward())
    server.configure()
    assert server._reached_target(1) is None


def test_overriding_test_model_without_a_metric_keeps_accuracy(temp_config, caplog):
    class Trainer(ComposableTrainer):
        def test_model(self, config, testset, sampler=None, **kwargs):
            return 0.5

    temp_config.trainer.target_accuracy = 0.5
    server = fedavg.Server(model=lambda: torch.nn.Linear(1, 1), trainer=Trainer)
    server.init_trainer()
    with caplog.at_level("INFO"):
        asyncio.run(server._test_global_model())
    assert "Global model accuracy: 50.00%" in caplog.text
    assert server._reached_target(server.accuracy) == "target_accuracy"
