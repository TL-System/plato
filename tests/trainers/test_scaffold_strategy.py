"""Independent numerical SCAFFOLD equations and ownership boundaries (A01-A05/A09)."""

import copy
import logging
from collections import OrderedDict

import pytest
import torch
from safetensors import SafetensorError
from torch.utils.data import TensorDataset

from plato.algorithms.private_state import PrivateState
from plato.callbacks.trainer import TrainerCallback
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.algorithms.scaffold_strategy import (
    SCAFFOLDUpdateStrategy,
)
from plato.trainers.strategies.base import TrainingContext
from plato.trainers.strategies.loss_criterion import MSELossStrategy
from plato.trainers.strategies.optimizer import DefaultOptimizerStrategy
from plato.trainers.strategies.training_step import GradientAccumulationStepStrategy
from tests.integration.utils import build_minimal_config, configure_environment


class ScalarModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.double))

    def forward(self, examples):
        return self.theta.expand_as(examples)


def quadratic_loss(outputs, labels):
    return 0.5 * (outputs - labels).square().mean()


def scalar_controls(value):
    return OrderedDict(theta=torch.tensor([value], dtype=torch.double))


def control_store(trainer, round_id):
    context = copy.copy(trainer.context)
    context.current_round = round_id
    return PrivateState(
        "scaffold", context, root=trainer.model_update_strategy.save_path
    )


def restore_controls(trainer, round_id=1):
    trainer.current_round = round_id
    trainer._set_run_context()
    trainer._load_private_state()
    return trainer.model_update_strategy.client_control_variate


def seed_controls(trainer, value=1.0):
    """Make the oracle's nonzero starting controls an accepted earlier visit."""
    store = control_store(trainer, 0)
    store.save({"strategy": scalar_controls(value)})
    restore_controls(trainer)
    return store.path


def prepare(context, strategy, optimizer, ci=1.0, c=2.0):
    strategy.setup(context)
    strategy.client_control_variate = scalar_controls(ci)
    context.state["server_control_variate"] = scalar_controls(c)
    strategy.on_train_start(context)
    context.state["optimizer"] = optimizer
    strategy.before_step(context)


@pytest.mark.parametrize(
    "gradients,expected_y,expected_ci", [([0.0], 0.9, 0.0), ([3.0, 1.0], 0.4, 2.0)]
)
def test_independent_main_equations(tmp_path, gradients, expected_y, expected_ci):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        model = ScalarModel()
        context = TrainingContext()
        context.model, context.client_id = model, 1
        strategy = SCAFFOLDUpdateStrategy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        prepare(context, strategy, optimizer)
        inbound = copy.deepcopy(context.state["server_control_variate"])
        for gradient in gradients:
            model.theta.grad = torch.full_like(model.theta, gradient)
            optimizer.step()
            context.state["optimizer_step_completed"] = True
            strategy.after_step(context)
        strategy.on_train_end(context)
        strategy.on_train_result_accepted(context)
        assert model.theta.item() == pytest.approx(expected_y, abs=1e-12)
        assert strategy.client_control_variate is not None
        assert strategy.client_control_variate["theta"].item() == pytest.approx(
            expected_ci, abs=1e-12
        )
        assert expected_ci == sum(gradients) / len(gradients)
        assert strategy.get_update_payload(context)["control_variate_delta"][
            "theta"
        ].item() == pytest.approx(expected_ci - 1, abs=1e-12)
        torch.testing.assert_close(
            context.state["server_control_variate"]["theta"], inbound["theta"]
        )
        strategy.on_train_cleanup(context, successful=True)
        assert not optimizer._optimizer_step_pre_hooks


@pytest.mark.parametrize("microbatches", [1, 3, 4])
def test_real_accumulation_updates_tail_and_empty_round(tmp_path, microbatches):
    config = build_minimal_config(rounds=2)
    config["trainer"].update(batch_size=2, epochs=1)
    config["parameters"]["optimizer"]["lr"] = 0.1
    with configure_environment(config, runtime_root=tmp_path):
        strategy = SCAFFOLDUpdateStrategy()
        trainer = ComposableTrainer(
            model=ScalarModel(),
            model_update_strategy=strategy,
            training_step_strategy=GradientAccumulationStepStrategy(2),
            loss_strategy=MSELossStrategy(),
        )
        assert isinstance(trainer.loss_strategy, MSELossStrategy)
        trainer.loss_strategy._criterion = quadratic_loss
        trainer.set_client_id(1)
        seed_controls(trainer)
        trainer.context.state["server_control_variate"] = scalar_controls(2.0)
        # Smaller last physical batch exercises equal microbatch weighting.
        size = microbatches * 2 - 1
        labels = torch.arange(size, dtype=torch.double).view(-1, 1) / 3
        data = TensorDataset(torch.ones_like(labels), labels)
        expected, gradients = 1.0, []
        for start in range(0, microbatches, 2):
            means = [
                labels[index * 2 : (index + 1) * 2].mean().item()
                for index in range(start, min(start + 2, microbatches))
            ]
            gradient = sum(expected - mean for mean in means) / len(means)
            gradients.append(gradient)
            expected -= 0.1 * (gradient - 1 + 2)
        run = {**config["trainer"], "run_id": "accum"}
        trainer.train_model(run, data, torch.utils.data.SequentialSampler(data))
        assert strategy.local_steps == (microbatches + 1) // 2
        assert trainer.model is not None
        assert trainer.model.theta.item() == pytest.approx(expected, abs=1e-12)
        assert strategy.client_control_variate is not None
        assert strategy.client_control_variate["theta"].item() == pytest.approx(
            sum(gradients) / len(gradients), abs=1e-12
        )
        saved_ci = strategy.client_control_variate["theta"].clone()
        empty = TensorDataset(torch.empty(0, 1).double(), torch.empty(0, 1).double())
        trainer.current_round = 2
        trainer.train_model(run, empty, [])
        assert strategy.local_steps == 0
        torch.testing.assert_close(strategy.client_control_variate["theta"], saved_ci)
        assert (
            strategy.get_update_payload(trainer.context)["control_variate_delta"][
                "theta"
            ].item()
            == 0.0
        )


def test_skipped_update_is_not_corrected(tmp_path):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        context = TrainingContext()
        context.model, context.client_id = ScalarModel(), 1
        strategy = SCAFFOLDUpdateStrategy()
        optimizer = torch.optim.SGD(context.model.parameters(), lr=0.1)
        prepare(context, strategy, optimizer)
        context.state["optimizer_step_completed"] = False
        strategy.after_step(context)
        strategy.on_train_end(context)
        strategy.on_train_result_accepted(context)
        assert context.model.theta.item() == 1.0
        assert strategy.local_steps == 0
        assert strategy.client_control_variate is not None
        assert strategy.client_control_variate["theta"].item() == 1.0


@pytest.mark.parametrize("rate", [0.0, -0.1, float("nan"), float("inf")])
def test_invalid_executed_rate_fails_before_update(tmp_path, rate):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        context = TrainingContext()
        context.model, context.client_id = ScalarModel(), 1
        strategy = SCAFFOLDUpdateStrategy()
        optimizer = torch.optim.SGD(context.model.parameters(), lr=0.1)
        prepare(context, strategy, optimizer)
        optimizer.param_groups[0]["lr"] = rate
        context.model.theta.grad = torch.ones_like(context.model.theta)
        with pytest.raises(ValueError, match="SCAFFOLD.*positive"):
            optimizer.step()
        assert context.model.theta.item() == 1.0
        assert not list(tmp_path.rglob("*.safetensors"))
        strategy.on_train_cleanup(context, successful=False)
        with pytest.raises(RuntimeError, match="successful"):
            strategy.get_update_payload(context)


def test_missing_optimizer_and_post_step_rate_capture_then_tail_rejection(tmp_path):
    config = build_minimal_config()
    config["trainer"].update(batch_size=1, epochs=1)
    config["parameters"]["optimizer"]["lr"] = 0.1

    class ChangeRate(DefaultOptimizerStrategy):
        def on_optimizer_step(self, optimizer, context):
            optimizer.param_groups[0]["lr"] = 0.025

    with configure_environment(config, runtime_root=tmp_path):
        strategy = SCAFFOLDUpdateStrategy()
        trainer = ComposableTrainer(
            model=ScalarModel(),
            model_update_strategy=strategy,
            optimizer_strategy=ChangeRate(),
            training_step_strategy=GradientAccumulationStepStrategy(2),
            loss_strategy=MSELossStrategy(),
        )
        trainer.set_client_id(1)
        with pytest.raises(ValueError, match="actual optimizer"):
            strategy.before_step(trainer.context)
        seed_controls(trainer)
        trainer.context.state["server_control_variate"] = scalar_controls(2.0)
        assert isinstance(trainer.loss_strategy, MSELossStrategy)
        trainer.loss_strategy._criterion = lambda outputs, labels: outputs.sum() * 0
        data = TensorDataset(torch.ones(3, 1).double(), torch.zeros(3, 1).double())
        with pytest.raises(ValueError, match="constant within"):
            trainer.train_model(
                {**config["trainer"], "run_id": "rate"}, data, [0, 1, 2]
            )
        # First correction uses the pre-step .1 despite the post-step .025.
        assert trainer.model is not None
        assert trainer.model.theta.item() == pytest.approx(0.9)
        assert strategy.local_steps == 1
        assert not control_store(trainer, 1).path.exists()
        assert trainer.context.state.get("client_control_variate_delta") is None
        assert trainer.optimizer is not None
        assert not trainer.optimizer._optimizer_step_pre_hooks


def test_final_tail_denominator_uses_executed_rate_before_post_hook(tmp_path):
    class ChangeRate(DefaultOptimizerStrategy):
        def on_optimizer_step(self, optimizer, context):
            optimizer.param_groups[0]["lr"] = 0.025

    config = build_minimal_config()
    config["parameters"]["optimizer"]["lr"] = 0.1
    with configure_environment(config, runtime_root=tmp_path):
        strategy = SCAFFOLDUpdateStrategy()
        trainer = ComposableTrainer(
            model=ScalarModel(),
            model_update_strategy=strategy,
            optimizer_strategy=ChangeRate(),
            training_step_strategy=GradientAccumulationStepStrategy(2),
            loss_strategy=MSELossStrategy(),
        )
        trainer.set_client_id(1)
        seed_controls(trainer)
        trainer.context.state["server_control_variate"] = scalar_controls(2.0)
        assert isinstance(trainer.loss_strategy, MSELossStrategy)
        trainer.loss_strategy._criterion = lambda outputs, labels: outputs.sum() * 0
        data = TensorDataset(torch.ones(1, 1).double(), torch.zeros(1, 1).double())
        trainer.train_model({**config["trainer"], "run_id": "tail"}, data, [0])
        assert trainer.model is not None
        assert trainer.model.theta.item() == pytest.approx(0.9)
        assert trainer.optimizer is not None
        assert trainer.optimizer.param_groups[0]["lr"] == 0.025
        assert strategy.learning_rate == 0.1 and strategy.local_steps == 1
        assert strategy.client_control_variate is not None
        assert strategy.client_control_variate["theta"].item() == pytest.approx(
            0.0, abs=1e-12
        )


class MixedParameters(ScalarModel):
    floating: torch.Tensor
    integer: torch.Tensor

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.double))
        self.bias = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.double))
        self.unused = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.double))
        self.excluded = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.double))
        self.frozen = torch.nn.Parameter(
            torch.tensor([1.0], dtype=torch.double), requires_grad=False
        )
        self.register_buffer("floating", torch.tensor([7.0], dtype=torch.double))
        self.register_buffer("integer", torch.tensor([5]))


def test_parameter_identity_reordered_equal_groups_buffers_and_exclusions(tmp_path):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        model = MixedParameters()
        context = TrainingContext()
        context.model, context.client_id = model, 1
        strategy = SCAFFOLDUpdateStrategy()
        strategy.setup(context)
        controls = OrderedDict(
            (name, torch.ones_like(value).double())
            for name, value in model.named_parameters()
            if value.requires_grad
        )
        strategy.client_control_variate = controls
        context.state["server_control_variate"] = OrderedDict(
            (name, value * 2) for name, value in controls.items()
        )
        inbound = copy.deepcopy(context.state["server_control_variate"])
        strategy.on_train_start(context)
        optimizer = torch.optim.SGD(
            [
                {"params": [model.bias, model.unused], "lr": 0.1},
                {"params": [model.weight, model.theta], "lr": 0.1},
            ]
        )
        context.state["optimizer"] = optimizer
        strategy.before_step(context)
        for parameter in (model.theta, model.weight, model.bias):
            parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        strategy.after_step(context)
        strategy.on_train_end(context)
        strategy.on_train_result_accepted(context)
        for parameter in (model.theta, model.weight, model.bias, model.unused):
            assert parameter.item() == pytest.approx(0.9)
        assert model.excluded.item() == model.frozen.item() == 1.0
        assert model.floating.item() == 7.0 and model.integer.item() == 5
        delta = strategy.get_update_payload(context)["control_variate_delta"]
        assert set(delta) == {"theta", "weight", "bias", "unused", "excluded"}
        assert delta["excluded"].item() == 0.0
        for name, value in inbound.items():
            torch.testing.assert_close(
                context.state["server_control_variate"][name], value
            )
        strategy.on_train_cleanup(context, successful=True)
        # Different constant LR is allowed in a later round; heterogeneous is not.
        strategy.on_train_start(context)
        optimizer.param_groups[0]["lr"] = 0.025
        context.state["optimizer"] = optimizer
        strategy.before_step(context)
        before = model.theta.clone()
        with pytest.raises(ValueError, match="equal positive LR"):
            optimizer.step()
        torch.testing.assert_close(model.theta, before)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"theta": torch.zeros(2).double()},
        {"theta": torch.tensor([float("nan")]).double()},
        {"theta": torch.zeros(1).double(), "unknown": torch.zeros(1)},
    ],
)
def test_invalid_controls_fail_before_mutation(tmp_path, bad):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        context = TrainingContext()
        context.model, context.client_id = ScalarModel(), 1
        strategy = SCAFFOLDUpdateStrategy()
        strategy.setup(context)
        context.state["server_control_variate"] = bad
        with pytest.raises(ValueError, match="SCAFFOLD control"):
            strategy.on_train_start(context)
        assert context.model.theta.item() == 1.0


@pytest.mark.parametrize("optimizer_name", ["momentum", "adam"])
def test_generic_optimizer_composition_matches_independent_raw_updates(
    tmp_path, caplog, optimizer_name
):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        context = TrainingContext()
        context.model, context.client_id = ScalarModel(), 1
        reference = copy.deepcopy(context.model)
        factory = lambda params: (
            torch.optim.SGD(params, lr=0.01, momentum=0.9)
            if optimizer_name == "momentum"
            else torch.optim.Adam(params, lr=0.01)
        )
        optimizer, raw_optimizer = (
            factory(context.model.parameters()),
            factory(reference.parameters()),
        )
        strategy = SCAFFOLDUpdateStrategy()
        with caplog.at_level(logging.WARNING):
            prepare(context, strategy, optimizer)
            for gradient in (3.0, 1.0):
                context.model.theta.grad = torch.full_like(
                    context.model.theta, gradient
                )
                reference.theta.grad = torch.full_like(reference.theta, gradient)
                raw_optimizer.step()
                with torch.no_grad():
                    reference.theta.sub_(0.01 * (2 - 1))
                optimizer.step()
                strategy.after_step(context)
            strategy.on_train_end(context)
            strategy.on_train_result_accepted(context)
        torch.testing.assert_close(
            context.model.theta, reference.theta, atol=1e-12, rtol=1e-12
        )
        expected_ci = 1 - 2 + (1 - reference.theta.item()) / (0.01 * 2)
        assert strategy.client_control_variate is not None
        assert strategy.client_control_variate["theta"].item() == pytest.approx(
            expected_ci, abs=1e-12
        )
        assert caplog.text.count("additive-control optimizer extension") == 1


def test_scaffold_reads_controls_only_from_the_run_folder(tmp_path):
    config = build_minimal_config(model_name="org/model")
    with configure_environment(config, runtime_root=tmp_path):
        root = tmp_path / "personal"
        root.mkdir()

        (root / "scaffold_cv_1.pkl").write_bytes(b"outside the session")
        strategy = SCAFFOLDUpdateStrategy(save_path=str(root))
        trainer = ComposableTrainer(model=ScalarModel(), model_update_strategy=strategy)
        trainer.set_client_id(1)
        assert restore_controls(trainer) is None
        path = seed_controls(trainer, 4.0)
        assert path.is_relative_to(root / "private")
        trainer.set_client_id(2)
        assert restore_controls(trainer) is None
        trainer.set_client_id(1)
        assert restore_controls(trainer)["theta"].item() == 4.0


def test_persistence_and_worker_state_failures_cannot_emit_old_delta(tmp_path):
    config = build_minimal_config(rounds=2)
    with configure_environment(config, runtime_root=tmp_path):
        strategy = SCAFFOLDUpdateStrategy()
        trainer = ComposableTrainer(model=ScalarModel(), model_update_strategy=strategy)
        trainer.set_client_id(1)
        trainer.current_round = 1
        data = TensorDataset(torch.empty(0, 1), torch.empty(0, 1))
        trainer.train_model(config["trainer"], data, [])
        assert strategy.get_update_payload(trainer.context)
        trainer.current_round = 2
        control_store(trainer, 2).path.mkdir()
        with pytest.raises(OSError):
            trainer.train_model(config["trainer"], data, [])
        with pytest.raises(RuntimeError, match="successful"):
            strategy.get_update_payload(trainer.context)
        with pytest.raises(ValueError, match="missing"):
            strategy.load_worker_state(None, trainer.context)
        control_store(trainer, 1).path.write_bytes(b"corrupt")
        with pytest.raises(SafetensorError):
            trainer.train_model(config["trainer"], data, [])


@pytest.mark.parametrize("existing_checkpoint", [False, True])
def test_direct_callback_failure_keeps_only_accepted_controls(
    tmp_path, existing_checkpoint
):
    class InterruptAtEnd(TrainerCallback):
        def on_train_run_end(self, trainer, config, **kwargs):
            raise RuntimeError("Deliberate post-training callback interruption")

    config = build_minimal_config()
    config["trainer"].update(batch_size=2, epochs=2)
    with configure_environment(config, runtime_root=tmp_path):
        strategy = SCAFFOLDUpdateStrategy()
        trainer = ComposableTrainer(
            model=ScalarModel(), callbacks=[InterruptAtEnd()],
            model_update_strategy=strategy,
            loss_strategy=MSELossStrategy(),
        )
        setattr(
            trainer.loss_strategy, "compute_loss",
            lambda outputs, labels, context: quadratic_loss(outputs, labels),
        )
        trainer.set_client_id(1)
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        trainer.current_round = 1
        trainer.context.state["server_control_variate"] = scalar_controls(2.0)
        canonical = control_store(trainer, 0).path
        if existing_checkpoint:
            seed_controls(trainer)
        original = canonical.read_bytes() if existing_checkpoint else None
        data = TensorDataset(torch.ones(2, 1).double(), torch.zeros(2, 1).double())
        with pytest.raises(RuntimeError, match="callback interruption"):
            trainer.train_model({**config["trainer"], "run_id": "direct-failure"},
                                data, [0, 1])
        assert strategy.client_control_variate is not None
        assert strategy.client_control_variate["theta"].item() == int(existing_checkpoint)
        assert not control_store(trainer, 1).path.exists()
        assert canonical.exists() is existing_checkpoint
        if existing_checkpoint:
            assert canonical.read_bytes() == original
        with pytest.raises(RuntimeError, match="successful"):
            strategy.get_update_payload(trainer.context)
        assert all(p == canonical for p in canonical.parent.glob("*"))
