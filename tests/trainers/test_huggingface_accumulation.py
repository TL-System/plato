"""Numerical regression coverage for full and partial HF accumulation windows."""

import math
from types import SimpleNamespace

import pytest
import torch

from plato.trainers.huggingface import (
    HuggingFaceCollateWrapper,
    HuggingFaceTrainingStepStrategy,
)
from plato.trainers.strategies.base import TrainingContext


class RegressionModel(torch.nn.Module):
    """A differentiable HF-style loss whose update has an independent oracle."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float64))

    def forward(self, input_ids, labels, **kwargs):
        return SimpleNamespace(loss=((self.weight * input_ids - labels) ** 2).mean())


@pytest.mark.parametrize("tail_at_last_batch", [True, False])
@pytest.mark.parametrize("batches", [2, 3, 5])
def test_accumulation_matches_mean_loss_windows(batches, tail_at_last_batch):
    model = RegressionModel()
    oracle = RegressionModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.4)
    oracle_optimizer = torch.optim.SGD(oracle.parameters(), lr=0.03, momentum=0.4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
    oracle_scheduler = torch.optim.lr_scheduler.StepLR(oracle_optimizer, 1, gamma=0.9)
    events = []

    class Callbacks:
        def _hf_on_pre_optimizer_step(self):
            events.append("pre")

        def _hf_on_optimizer_step(self):
            events.append("post")

    context = TrainingContext()
    context.device = torch.device("cpu")
    context.state["hf_trainer"] = Callbacks()
    strategy = HuggingFaceTrainingStepStrategy(2)
    strategy.setup(context)
    oracle_losses = []
    actual_updates = 0
    for index in range(batches):
        # One target token each: the first label of a row is never predicted.
        inputs = torch.tensor([[index + 1.0] * 2], dtype=torch.float64)
        labels = torch.tensor([[0.5 - index] * 2], dtype=torch.float64)
        context.state["is_last_batch"] = tail_at_last_batch and index == batches - 1
        loss = strategy.training_step(
            model, optimizer, {"input_ids": inputs}, labels, None, context
        )
        assert torch.isfinite(loss)
        oracle_losses.append(oracle(inputs, labels).loss)
        expected_update = (index + 1) % 2 == 0 or context.state["is_last_batch"]
        assert context.state["optimizer_step_completed"] is expected_update
        if expected_update:
            torch.stack(oracle_losses).mean().backward()
            oracle_optimizer.step()
            oracle_optimizer.zero_grad()
            oracle_losses = []
            scheduler.step()
            oracle_scheduler.step()
            actual_updates += 1
            torch.testing.assert_close(model.weight, oracle.weight)

    finalized = strategy.finalize(model, optimizer, context)
    if oracle_losses:
        assert finalized is not None
        assert context.state["optimizer_step_completed"] is True
        torch.stack(oracle_losses).mean().backward()
        oracle_optimizer.step()
        oracle_scheduler.step()
        scheduler.step()
        actual_updates += 1
    else:
        assert finalized is None
    torch.testing.assert_close(model.weight, oracle.weight)
    assert events == [event for _ in range(actual_updates) for event in ("pre", "post")]
    assert scheduler.last_epoch == oracle_scheduler.last_epoch == actual_updates
    assert context.state["grad_accum_counter"] == 0
    assert strategy.finalize(model, optimizer, context) is None
    assert context.state["optimizer_step_completed"] is False
    assert strategy.optimizer_steps_per_epoch(batches) == (batches + 1) // 2


def _tiny_causal_lm(directory):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from tests.test_utils.qwen3 import create_tiny_qwen3

    create_tiny_qwen3(directory)
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float64)
    return model, HuggingFaceCollateWrapper(AutoTokenizer.from_pretrained(directory))


def _row(length, masked=0):
    tokens = [3 + (5 * length + index) % 20 for index in range(length)]
    return {
        "input_ids": tokens,
        "attention_mask": [1] * length,
        "labels": [-100] * masked + tokens[masked:],
    }


def _updates(model, collate, batches, steps, finalize=False):
    """Return the gradients and the logged loss of every optimizer step."""
    updates = []

    class Capture:
        def _hf_on_pre_optimizer_step(self):
            grads = [p.grad for p in model.parameters()]
            updates.append([grad.clone() for grad in grads if grad is not None])

        def _hf_on_optimizer_step(self):
            pass

    context = TrainingContext()
    context.device = torch.device("cpu")
    context.state["hf_trainer"] = Capture()
    strategy = HuggingFaceTrainingStepStrategy(steps)
    strategy.setup(context)
    # A zero rate keeps the weights fixed, so every window is comparable.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    losses = []
    for index, rows in enumerate(batches):
        context.state["is_last_batch"] = not finalize and index == len(batches) - 1
        examples, labels = collate(rows)
        strategy.training_step(model, optimizer, examples, labels, None, context)
        if context.state["optimizer_step_completed"]:
            losses.append(context.state["step_loss"].item())
    if finalize:
        loss = strategy.finalize(model, optimizer, context)
        if loss is not None:
            losses.append(loss.item())
    return list(zip(updates, losses, strict=True))


@pytest.mark.parametrize("finalize", [False, True])
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([_row(8), _row(8), _row(8), _row(8)], id="equal-lengths"),
        pytest.param([_row(19), _row(3), _row(9), _row(5)], id="unequal-lengths"),
        pytest.param([_row(12, 10), _row(12), _row(12, 4), _row(12)], id="masked"),
        pytest.param([_row(9), _row(9, 9), _row(5), _row(7)], id="no-target-tokens"),
        pytest.param([_row(19), _row(3)], id="partial-window"),
        pytest.param([_row(4 + 3 * i, i) for i in range(6)], id="full-and-partial"),
    ],
)
def test_accumulated_step_matches_one_large_batch(tmp_path, rows, finalize):
    model, collate = _tiny_causal_lm(tmp_path)
    windows = [rows[start : start + 4] for start in range(0, len(rows), 4)]

    accumulated = _updates(model, collate, [[row] for row in rows], 4, finalize)
    large = [_updates(model, collate, [window], 1)[0] for window in windows]

    assert len(accumulated) == len(large)
    for (gradients, loss), (expected, expected_loss) in zip(accumulated, large):
        torch.testing.assert_close(gradients, expected)
        assert loss == pytest.approx(expected_loss)


@pytest.mark.parametrize("finalize", [False, True])
def test_window_without_target_tokens_takes_no_step(tmp_path, finalize):
    model, collate = _tiny_causal_lm(tmp_path)
    batches = [[_row(9)], [_row(5)], [_row(9, 9)]]

    ((gradients, loss),) = _updates(model, collate, batches, 2, finalize)

    assert gradients and loss > 0


def test_single_step_keeps_the_models_own_gradient_and_loss(tmp_path):
    model, collate = _tiny_causal_lm(tmp_path)
    rows = [_row(19), _row(3), _row(12, 10)]

    ((gradients, loss),) = _updates(model, collate, [rows], 1)

    model.zero_grad()
    examples, labels = collate(rows)
    expected = model(**examples, labels=labels).loss
    expected.backward()
    assert loss == expected.item()
    for gradient, parameter in zip(gradients, model.parameters(), strict=True):
        assert torch.equal(gradient, parameter.grad)


def test_hf_empty_partition_has_no_accumulation_or_update(tmp_path):
    from plato.trainers.huggingface import Trainer
    from tests.integration.utils import configure_environment
    from tests.test_utils.qwen3 import create_tiny_qwen3, reference_config

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    with configure_environment(config):
        trainer = Trainer(model=RegressionModel())
        trainer.train_model(config["trainer"], [_row(3)], [])
        assert trainer.train_loader is not None
        assert len(trainer.train_loader) == 0
        assert trainer.context.state["num_samples"] == 0
        assert trainer.context.state["local_optimizer_steps"] == 0
        assert trainer._hf_state.global_step == 0


@pytest.mark.parametrize("stop_after_tail", [False, True])
def test_real_hf_trainer_tail_callbacks_scheduler_and_control_flags(
    tmp_path,
    stop_after_tail,
):
    from transformers import TrainerCallback

    from plato.trainers.huggingface import Trainer
    from plato.trainers.strategies.lr_scheduler import DefaultLRSchedulerStrategy
    from tests.integration.utils import configure_environment
    from tests.test_utils.qwen3 import create_tiny_qwen3, reference_config

    directory = create_tiny_qwen3(tmp_path / "model")
    config = reference_config(directory)
    config["trainer"].update(
        gradient_accumulation_steps=2,
        optimizer="SGD",
        epochs=2 if stop_after_tail else 1,
    )
    config["parameters"]["optimizer"] = {"lr": 0.03, "momentum": 0.4}
    dataset = [
        {
            "input_ids": [1, index + 2],
            "attention_mask": [1, 1],
            "labels": [0, index + 1],
        }
        for index in range(5)
    ]
    events = []

    class TailControl(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            events.append("pre")

        def on_optimizer_step(self, args, state, control, **kwargs):
            events.append("post")

        def on_step_end(self, args, state, control, **kwargs):
            events.append("end")
            control.should_log = True
            if stop_after_tail and state.global_step == 3:
                control.should_training_stop = True
            return control

        def on_log(self, args, state, control, **kwargs):
            events.append("log")

    with configure_environment(config):
        model, oracle = RegressionModel(), RegressionModel()
        trainer = Trainer(model=model, callbacks=[TailControl()])
        trainer.lr_scheduler_strategy = DefaultLRSchedulerStrategy(
            scheduler_fn=lambda optimizer: torch.optim.lr_scheduler.StepLR(
                optimizer,
                1,
                gamma=0.9,
            )
        )
        oracle_optimizer = torch.optim.SGD(oracle.parameters(), lr=0.03, momentum=0.4)
        for offset in range(0, len(dataset), 2):
            losses = []
            for row in dataset[offset : offset + 2]:
                losses.append(
                    oracle(
                        torch.tensor(row["input_ids"], dtype=torch.float64),
                        torch.tensor(row["labels"], dtype=torch.float64),
                    ).loss
                )
            torch.stack(losses).mean().backward()
            oracle_optimizer.step()
            oracle_optimizer.zero_grad()
        trainer.train_model(config["trainer"], dataset, None)
        torch.testing.assert_close(model.weight, oracle.weight)
        assert events == [
            event for _ in range(3) for event in ("pre", "post", "end", "log")
        ]
        assert trainer._hf_state.global_step == 3
        assert trainer.context.state["optimizer_updates_per_epoch"] == 3
        assert trainer.lr_scheduler is not None
        assert trainer.optimizer is not None
        assert trainer.lr_scheduler.last_epoch == 1
        assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.027)
        assert trainer.current_epoch == 1
        assert not any(trainer._hf_pending_actions.values())


def _hf_run(tmp_path, dataset, *callbacks, **trainer_config):
    """Train a tiny model with a Hugging Face trainer and return the trainer."""
    from plato.trainers.huggingface import Trainer
    from tests.integration.utils import configure_environment
    from tests.test_utils.qwen3 import create_tiny_qwen3, reference_config

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    config["trainer"].pop("max_concurrency", None)
    config["trainer"].update(optimizer="SGD", **trainer_config)
    config["parameters"]["optimizer"] = {"lr": 0.03}
    with configure_environment(config):
        trainer = Trainer(model=RegressionModel(), callbacks=list(callbacks))
        trainer.train(dataset, None)
    return trainer


FIVE_ROWS = [
    {"input_ids": [1, i + 2], "attention_mask": [1, 1], "labels": [0, i + 1]}
    for i in range(5)
]


@pytest.mark.parametrize("window, steps", [(1, 5), (2, 3)])
def test_requests_at_the_end_of_an_epoch_are_answered_there(tmp_path, window, steps):
    from transformers import TrainerCallback

    logged = []

    class AskAtEpochEnd(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_log = control.should_training_stop = True
            return control

        def on_log(self, args, state, control, **kwargs):
            logged.append(state.global_step)

    trainer = _hf_run(
        tmp_path,
        FIVE_ROWS,
        AskAtEpochEnd(),
        gradient_accumulation_steps=window,
        epochs=2,
    )
    assert trainer.context.state["local_optimizer_steps"] == steps
    assert trainer.current_epoch == 1 and logged == [steps]


def test_the_last_epoch_answers_its_requests(tmp_path):
    from transformers import TrainerCallback

    logged = []

    class LogEveryEpoch(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_log = True
            return control

        def on_log(self, args, state, control, **kwargs):
            logged.append(state.global_step)

    _hf_run(
        tmp_path,
        FIVE_ROWS,
        LogEveryEpoch(),
        gradient_accumulation_steps=2,
        epochs=2,
    )
    assert logged == [3, 6]


@pytest.mark.parametrize("ask_at", ["on_epoch_begin", "on_step_begin"])
def test_a_stop_never_leaves_a_window_open(tmp_path, ask_at):
    from transformers import TrainerCallback

    def stop(self, args, state, control, **kwargs):
        control.should_training_stop = True
        return control

    trainer = _hf_run(
        tmp_path,
        FIVE_ROWS,
        type("Stop", (TrainerCallback,), {ask_at: stop})(),
        gradient_accumulation_steps=2,
        epochs=2,
    )
    assert trainer.context.state["local_optimizer_steps"] == 1
    assert trainer.context.state["grad_accum_counter"] == 0


@pytest.mark.parametrize("window", [1, 2])
def test_window_without_targets_changes_nothing(tmp_path, window):
    model, collate = _tiny_causal_lm(tmp_path)
    context = TrainingContext()
    context.device = torch.device("cpu")
    strategy = HuggingFaceTrainingStepStrategy(window)
    strategy.setup(context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0)

    def train(rows):
        for index in range(window):
            context.state["is_last_batch"] = index == window - 1
            examples, labels = collate(rows)
            strategy.training_step(model, optimizer, examples, labels, None, context)

    train([_row(9)])
    assert context.state["optimizer_step_completed"] is True
    before = [parameter.detach().clone() for parameter in model.parameters()]
    train([_row(9, 9)])
    assert context.state["optimizer_step_completed"] is False
    assert {int(state["step"]) for state in optimizer.state.values()} == {1}
    for parameter, old in zip(model.parameters(), before, strict=True):
        assert torch.equal(parameter, old)


@pytest.mark.parametrize("window", [1, 2])
def test_rows_without_targets_do_not_hide_the_epoch_loss(tmp_path, window):
    empty = {**FIVE_ROWS[0], "labels": [-100, -100]}
    trainer = _hf_run(
        tmp_path,
        FIVE_ROWS[:2] + [empty] * window,
        gradient_accumulation_steps=window,
        epochs=1,
    )
    assert trainer.context.state["local_optimizer_steps"] == 2 // window
    assert math.isfinite(trainer.run_history.get_latest_metric("train_loss"))


@pytest.mark.parametrize("through_train", [True, False])
def test_local_steps_need_no_epochs(tmp_path, through_train):
    from transformers import TrainerCallback

    from plato.trainers.huggingface import Trainer
    from tests.integration.utils import configure_environment
    from tests.test_utils.qwen3 import create_tiny_qwen3, reference_config

    seen = []

    class Watch(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            seen.append((state.max_steps, state.num_train_epochs))

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    config["trainer"].update(
        optimizer="SGD", local_steps_per_round=4, gradient_accumulation_steps=2
    )
    config["trainer"].pop("max_concurrency", None)
    del config["trainer"]["epochs"]
    with configure_environment(config):
        trainer = Trainer(model=RegressionModel(), callbacks=[Watch()])
        if through_train:
            trainer.train(FIVE_ROWS, None)
        else:
            trainer.train_model(config["trainer"], FIVE_ROWS, None)
    # Three updates fit into an epoch, so four of them end inside the second.
    assert seen == [(4, 2)] * 4
