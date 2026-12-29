"""Personalized inference and update rules on small, deterministic models."""

import copy
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from plato.algorithms.fedavg_personalized import Algorithm
from plato.callbacks.trainer import TrainerCallback
from plato.models import registry
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.algorithms import (
    APFLUpdateStrategy,
    DittoUpdateStrategy,
    FedALAUpdateStrategy,
)
from plato.trainers.strategies.base import TrainingContext
from tests.integration.utils import build_minimal_config, configure_environment

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/personalized_fl"


def classifier(*, shared=False):
    model = torch.nn.Linear(1, 2)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.tensor([2.0, 0.0] if shared else [0.0, 1.0]))
    return model


def test_apfl_tests_mixed_predictions_with_current_alpha(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / "apfl"))
    import apfl_trainer

    monkeypatch.setattr(registry, "get", classifier)
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        model = classifier(shared=True)
        trainer = apfl_trainer.Trainer(model=model)
        trainer.set_client_id(1)
        dataset = TensorDataset(torch.ones(2, 1), torch.ones(2, dtype=torch.long))
        assert trainer.test(dataset) == 0.0
        strategy = trainer.model_update_strategy
        strategy.load_private_state(None, trainer.context)
        strategy.on_train_start(trainer.context)
        strategy.personalized_model.load_state_dict(classifier().state_dict())
        for alpha, accuracy in [(0.6, 0.0), (0.8, 1.0)]:
            trainer.context.state["apfl_alpha"] = alpha
            assert trainer.test(dataset) == accuracy
            assert trainer.model is model
        torch.testing.assert_close(model.bias, torch.tensor([2.0, 0.0]))


@pytest.mark.parametrize("family", [APFLUpdateStrategy, DittoUpdateStrategy])
def test_personal_model_starts_from_received_weights_once(tmp_path, family):
    def network(value):
        model = torch.nn.Sequential(torch.nn.Linear(1, 2), torch.nn.BatchNorm1d(2))
        for tensor in model.state_dict().values():
            tensor.fill_(value)
        return model

    class TrainPrivate(TrainerCallback):
        def on_train_epoch_start(self, trainer, config, **kwargs):
            strategy = trainer.model_update_strategy
            personal = strategy.personalized_model.state_dict()
            if trainer.current_round == 1:
                received = network(5).state_dict()
                torch.testing.assert_close(personal, received)
                if isinstance(strategy, APFLUpdateStrategy):
                    assert strategy.alpha == 0.5
                    assert "apfl_personalized_optimizer" not in trainer.context.state
                if isinstance(strategy, DittoUpdateStrategy):
                    torch.testing.assert_close(strategy.initial_global_weights, received)
                for tensor in personal.values():
                    tensor.fill_(7)
                torch.testing.assert_close(trainer.model.state_dict(), received)

    config = build_minimal_config(rounds=2)
    with configure_environment(config, runtime_root=tmp_path):
        def visit(client_id, round_id, received):
            strategy = family(model_fn=lambda: network(1))
            trainer = ComposableTrainer(
                model=network(received),
                model_update_strategy=strategy,
                callbacks=[TrainPrivate],
            )
            trainer.set_client_id(client_id)
            trainer.current_round = round_id
            trainer.train_model(config["trainer"], TensorDataset(torch.ones(1)), [])
            return strategy.personalized_model.state_dict()

        torch.testing.assert_close(visit(1, 1, 5), network(7).state_dict())
        torch.testing.assert_close(visit(1, 2, 9), network(7).state_dict())
        torch.testing.assert_close(visit(2, 2, 9), network(9).state_dict())


def test_ditto_final_test_uses_private_model_but_uploads_global(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / "ditto"))
    import ditto_trainer

    monkeypatch.setattr(registry, "get", classifier)
    config = build_minimal_config(rounds=1)
    with configure_environment(config, runtime_root=tmp_path):
        model = classifier()
        trainer = ditto_trainer.Trainer(model=model)
        trainer.set_client_id(1)
        dataset = TensorDataset(torch.ones(2, 1), torch.ones(2, dtype=torch.long))
        trainer.current_round = 1
        trainer.train_model(config["trainer"], dataset, [])
        model.load_state_dict(classifier(shared=True).state_dict())
        trainer.current_round = 2
        trainer.train_model(config["trainer"], dataset, [0, 1])
        algorithm = Algorithm(trainer)
        algorithm.set_client_id(1)
        assert trainer.test(dataset) == 1.0
        assert trainer.model is model
        assert algorithm.extract_weights()["bias"].argmax().item() == 0


@pytest.mark.parametrize(
    ("initial", "steps", "expected"),
    [
        (1.0, 1, 0.8),  # 1 - 0.1 * (2 + 0), no pull on the first visit.
        (2.0, 1, 1.5),  # 2 - 0.1 * (4 + 1).
        (2.0, 2, 0.7),  # 1.5 - 0.1 * (3 + 0.5 + 0.9 * 5) with momentum.
    ],
)
def test_ditto_uses_the_distance_before_each_step(tmp_path, initial, steps, expected):
    """Algorithm 1 with F(v) = v², broadcast w = 1 and lambda = 1."""
    config = build_minimal_config()
    config["parameters"]["optimizer"] = {"lr": 0.1, "momentum": 0.9}
    with configure_environment(config, runtime_root=tmp_path):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.double)
        model.weight.detach().fill_(1.0)
        context = TrainingContext()
        context.model, context.client_id = model, 1
        update = DittoUpdateStrategy(
            ditto_lambda=1.0,
            model_fn=lambda: copy.deepcopy(model),
            personalization_epochs=1,
        )
        update.setup(context)
        saved = None
        if initial != 1.0:
            saved = {"weight": torch.full_like(model.weight, initial)}
        update.load_private_state(saved, context)
        update.on_train_start(context)
        # Local shared training must not change the reference for the penalty.
        model.weight.detach().fill_(3.0)
        batch = torch.ones_like(model.weight), torch.zeros_like(model.weight)
        context.state["train_loader"] = [batch] * steps
        context.state["loss_criterion"] = torch.nn.MSELoss()
        update.on_train_end(context)

        assert isinstance(update.personalized_model, torch.nn.Linear)
        actual = update.personalized_model.weight.item()
        assert actual == pytest.approx(expected, abs=1e-12)
        assert model.weight.item() == 3.0


def test_ditto_uses_configured_optimizer_for_personal_steps(tmp_path):
    config = build_minimal_config()
    config["trainer"]["optimizer"] = "Adam"
    config["parameters"]["optimizer"] = {"lr": 0.2, "weight_decay": 0.03}
    with configure_environment(config, runtime_root=tmp_path):
        context = TrainingContext()
        context.model, context.client_id = classifier(), 1
        update = DittoUpdateStrategy(
            ditto_lambda=0, model_fn=classifier, personalization_epochs=2
        )
        update.setup(context)
        update.load_private_state(None, context)
        update.on_train_start(context)
        batch = torch.ones(1, 1), torch.tensor([0])
        context.state["train_loader"] = [batch]
        update.on_train_end(context)
        reference = classifier()
        optimizer = torch.optim.Adam(reference.parameters(), lr=0.2, weight_decay=0.03)
        for _ in range(2):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(reference(batch[0]), batch[1]).backward()
            optimizer.step()
        assert update.personalized_model is not None
        torch.testing.assert_close(
            update.personalized_model.state_dict(), reference.state_dict()
        )


@pytest.mark.parametrize("family", ["ditto", "fedala"])
def test_personal_training_honors_configured_loss(tmp_path, family):
    config = build_minimal_config()
    config["trainer"]["loss_criterion"] = "MSELoss"
    with configure_environment(config, runtime_root=tmp_path):
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1)
        context = TrainingContext()
        context.model, context.client_id, context.current_epoch = model, 1, 1
        data = TensorDataset(torch.ones(2, 1), torch.zeros(2, 1))
        context.state["train_loader"] = DataLoader(data, batch_size=2)
        if family == "ditto":
            ditto = DittoUpdateStrategy(
                model_fn=lambda: copy.deepcopy(model), personalization_epochs=1
            )
            ditto.setup(context)
            ditto.load_private_state(None, context)
            ditto.on_train_start(context)
            ditto.on_train_end(context)
            assert isinstance(ditto.personalized_model, torch.nn.Linear)
            assert ditto.personalized_model.weight.item() < 1.0
        else:
            ala = FedALAUpdateStrategy(
                eta=0.2, rand_percent=100, batch_size=2, max_ala_epochs=1
            )
            ala.on_train_start(context)
            ala.local_model_state = {"weight": torch.zeros(1, 1)}
            ala.before_step(context)
            assert model.weight.item() == pytest.approx(0.6)


def test_perfedavg_momentum_contains_only_meta_gradients(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / "perfedavg"))
    from perfedavg_trainer import PerFedAvgTrainingStepStrategy

    config = build_minimal_config()
    config["algorithm"].update(alpha=0.2, beta=0.1)
    with configure_environment(config, runtime_root=tmp_path):
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.3, momentum=0.9)
        context = TrainingContext()
        context.current_round = 1
        x = torch.ones(1, 1)
        context.state["train_loader"] = [(x, x)]
        step = PerFedAvgTrainingStepStrategy()
        weight, momentum = 1.0, 0.0
        for _ in range(2):
            step.training_step(
                model, optimizer, x, x * 0, torch.nn.functional.mse_loss, context
            )
            adapted = weight - 0.2 * (2 * weight)
            momentum = 0.9 * momentum + 2 * (adapted - 1)
            weight -= 0.1 * momentum
            assert model.weight.item() == pytest.approx(weight)
