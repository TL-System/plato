"""Private optimizer state is chosen by the assignment, even on a fresh worker."""

import os

import pytest
import torch
from torch.utils.data import SequentialSampler, TensorDataset

from plato.callbacks.trainer import TrainerCallback
from plato.config import Config
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.base import ModelUpdateStrategy, TestingStrategy
from tests.integration.utils import build_minimal_config, configure_environment


def data():
    return TensorDataset(torch.eye(2), torch.tensor([0, 1]))


def train_round(round_id, global_round=0, *, callbacks=None):
    """One batch per visit. The Adam step counter records every continuation."""
    trainer = ComposableTrainer(model=torch.nn.Linear(2, 2), callbacks=callbacks)
    trainer.set_client_id(1)
    trainer.current_global_round = global_round
    trainer.current_round = round_id
    dataset = data()
    trainer.train(dataset, SequentialSampler(dataset))
    assert trainer.optimizer is not None
    return int(next(iter(trainer.optimizer.state.values()))["step"])


@pytest.fixture
def optimizer_config(tmp_path):
    config = build_minimal_config(rounds=12)
    config["trainer"].update(optimizer="Adam", preserve_optimizer_state=True)
    config["parameters"]["optimizer"] = {"lr": 0.1}
    with configure_environment(config, runtime_root=tmp_path) as run:
        run.params["session_id"] = "attempts"
        yield run


def test_two_local_rounds_in_each_global_round(optimizer_config):
    optimizer_config.algorithm.update(cross_silo=True, local_rounds=2)
    optimizer_config.trainer.rounds = 2
    visits = [(1, 1, 1), (1, 2, 2), (2, 1, 3), (2, 2, 4)]
    for global_round, local_round, steps in visits:
        assert train_round(local_round, global_round) == steps
        assert train_round(local_round, global_round) == steps


def test_async_gaps_and_retries_use_the_last_participation(optimizer_config):
    optimizer_config.server.synchronous = False
    assert [train_round(r) for r in (1, 5, 5, 11, 11)] == [1, 2, 2, 3, 3]


def test_personalization_is_terminal_even_after_an_extension(optimizer_config):
    optimizer_config.trainer.rounds = 2
    assert train_round(2) == 1
    assert train_round(3) == 2
    assert train_round(3) == 2
    # This client missed the first new regular round.
    optimizer_config.trainer.rounds = 4
    assert train_round(4) == 2
    assert train_round(5) == 3


def private_files(root):
    return {
        p: p.read_bytes() for p in (root / "models/private").rglob("*") if p.is_file()
    }


class Reject(TrainerCallback):
    def on_train_run_end(self, trainer, config, **kwargs):
        raise OSError("rejected result")


def test_only_two_versions_and_no_write_on_rejection(optimizer_config, tmp_path):
    for r in (2, 5, 7):
        train_round(r)
    before = private_files(tmp_path)
    assert len(before) == 2
    with pytest.raises(OSError, match="rejected result"):
        train_round(8, callbacks=[Reject])
    assert private_files(tmp_path) == before
    assert train_round(7) == 3


class CheckRun(ModelUpdateStrategy):
    def on_train_start(self, context):
        context.state["observed"] = (
            Config().params.get("session_id"),
            context.session_id,
            context.client_id,
            context.current_round,
            context.current_global_round,
            os.getpid(),
        )

    @property
    def requires_worker_state(self):
        return True

    def get_worker_state(self, context):
        return context.state["observed"]

    def load_worker_state(self, state, context):
        context.state["observed"] = state


class CheckTest(TestingStrategy):
    def test_model(self, model, config, testset, sampler, context):
        return float(
            Config().params.get("session_id") == "attempts"
            and context.session_id == "attempts"
            and context.client_id == 3
            and context.current_round == 9
            and context.current_global_round == 2
        )


@pytest.mark.parametrize("spawn", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_train_and_test_hooks_have_the_assignment(tmp_path, spawn):
    config = build_minimal_config(rounds=10, total_clients=3)
    if spawn:
        config["trainer"]["max_concurrency"] = 1
    with configure_environment(config, runtime_root=tmp_path) as run:
        trainer = ComposableTrainer(
            model=torch.nn.Linear(2, 2),
            model_update_strategy=CheckRun(),
            testing_strategy=CheckTest(),
        )
        run.params["session_id"] = "attempts"
        trainer.set_client_id(3)
        trainer.current_round = 9
        trainer.current_global_round = 2
        trainer.train(data(), None)
        *identity, pid = trainer.context.state["observed"]
        assert (pid != os.getpid()) == spawn
        assert trainer.test(data()) == 1.0
        assert identity == ["attempts", "attempts", 3, 9, 2]


class Counter(ModelUpdateStrategy):
    """A private value and the optimizer must commit together in the parent."""

    private_state_name = "counter"

    def load_private_state(self, state, context):
        self.steps = state or 0

    def after_step(self, context):
        self.steps += 1

    def on_train_result_accepted(self, context):
        context.state["accepted_by"] = os.getpid()

    def get_private_state(self, context):
        return self.steps


@pytest.mark.parametrize("spawn", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_save_failure_rejects_the_whole_result(tmp_path, monkeypatch, spawn):
    config = build_minimal_config(rounds=4)
    config["trainer"].update(optimizer="AdamW", preserve_optimizer_state=True)
    config["parameters"]["optimizer"] = {"lr": 0.1}
    if spawn:
        config["trainer"]["max_concurrency"] = 1
    with configure_environment(config, runtime_root=tmp_path) as run:
        run.params["session_id"] = "trial"
        strategy = Counter()
        trainer = ComposableTrainer(
            model=torch.nn.Linear(2, 2), model_update_strategy=strategy
        )
        trainer.set_client_id(1)
        trainer.current_round = 1
        trainer.train(data(), None)
        assert strategy.steps == 1
        assert trainer.context.state["accepted_by"] == os.getpid()
        before = private_files(tmp_path)
        assert len(before) == 1
        trainer.current_round = 2

        def reject(source, target):
            assert os.getpid() == trainer.context.state["accepted_by"]
            raise OSError("cannot publish")

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", reject)
            with pytest.raises(OSError, match="cannot publish"):
                trainer.train(data(), None)
        assert private_files(tmp_path) == before
        trainer.train(data(), None)
        assert strategy.steps == 2
        assert len(private_files(tmp_path)) == 2
        assert not list((tmp_path / "models").glob("*.train.safetensors"))
