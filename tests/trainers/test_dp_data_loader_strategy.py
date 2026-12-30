import logging

import pytest
import torch
from torch.utils.data import SubsetRandomSampler, TensorDataset

pytest.importorskip("opacus", reason="The base environment omits differential privacy")

from plato.trainers.diff_privacy import DPDataLoaderStrategy, DPOptimizerStrategy
from plato.trainers.strategies.base import TrainingContext


@pytest.mark.parametrize("cross_silo", [False, True])
def test_run_budget_and_spent_epsilon_per_round(temp_config, caplog, cross_silo):
    """Spend one budget even when this client trains in every round."""
    from plato.trainers.diff_privacy import Trainer

    torch.manual_seed(12)
    temp_config.algorithm.update(cross_silo=cross_silo, local_rounds=4)
    config = temp_config.trainer
    config.update(
        rounds=3,
        epochs=2,
        batch_size=4,
        dp_epsilon=5.0,
        dp_delta=1e-5,
        max_physical_batch_size=2,
    )
    trainer = Trainer(model=torch.nn.Linear(2, 2))
    trainer.set_client_id(7)
    data = TensorDataset(torch.randn(16, 2), torch.arange(16) % 2)
    spent = []
    round_ids = [1, 2, 3, 4] * 3 if cross_silo else [1, 2, 3]
    with caplog.at_level(logging.INFO):
        for round_id in round_ids:
            trainer.current_round = round_id
            trainer.train_model(
                {**config, "run_id": "budget"}, data, list(range(len(data)))
            )
            assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
            engine = trainer.optimizer_strategy.privacy_engine
            assert engine is not None
            spent.append(engine.accountant.get_epsilon(config.dp_delta))

    assert 0 < spent[0] and all(a < b for a, b in zip(spent, spent[1:]))
    assert spent[-1] <= config.dp_epsilon
    assert spent[-1] == pytest.approx(config.dp_epsilon, abs=0.01)
    for round_id, epsilon in zip(round_ids, spent, strict=True):
        assert (
            f"[Client #7] Round {round_id} cumulative epsilon={epsilon:.6f} at "
            f"delta={config.dp_delta} for all rounds this client has trained."
        ) in caplog.messages


@pytest.mark.parametrize(("batches", "charged"), [(92, 92), (93, 92), (94, 94)])
def test_private_noise_covers_every_planned_round(temp_config, batches, charged):
    """Opacus rounds 93 batches down to 92 and leaves both neighbors alone."""
    from opacus.accountants.utils import get_noise_multiplier

    from plato.trainers.diff_privacy import Trainer

    torch.manual_seed(17)
    config = temp_config.trainer
    config.update(rounds=2, epochs=1, batch_size=4, dp_epsilon=10, dp_delta=1e-5)
    rows = batches * config.batch_size
    data = TensorDataset(torch.randn(rows, 2), torch.arange(rows) % 2)
    trainer = Trainer(model=torch.nn.Linear(2, 2))
    trainer.set_client_id(1)
    for round_id in range(1, config.rounds + 1):
        trainer.current_round = round_id
        trainer.train(data, range(rows))

    assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
    engine = trainer.optimizer_strategy.privacy_engine
    assert engine is not None
    steps = charged * config.rounds * config.epochs
    noise = get_noise_multiplier(
        target_epsilon=config.dp_epsilon,
        target_delta=config.dp_delta,
        sample_rate=1 / charged,
        steps=steps,
    )
    assert engine.accountant.history == [(noise, 1 / charged, steps)]
    assert engine.get_epsilon(config.dp_delta) <= config.dp_epsilon


def test_logged_epsilon_follows_the_client_across_processes(
    temp_config, caplog, monkeypatch
):
    """Moving a client, or resuming a run, must not hide what it has spent."""
    from plato.config import Config
    from plato.trainers.diff_privacy import Trainer

    config = temp_config.trainer
    config.update(rounds=4, batch_size=4, dp_epsilon=5.0, dp_delta=1e-5)
    data = TensorDataset(torch.randn(16, 2), torch.arange(16) % 2)
    monkeypatch.setitem(Config().params, "session_id", "first-run")

    def train(trainer, client_id, round_id):
        """Return the epsilon in the log after one round."""
        caplog.clear()
        trainer.set_client_id(client_id)
        trainer.current_round = round_id
        trainer.train(data, list(range(len(data))))
        reports = [message for message in caplog.messages if "epsilon=" in message]
        assert len(reports) == 1
        return float(reports[0].partition("epsilon=")[2].split()[0])

    with caplog.at_level(logging.INFO):
        # Each trainer stands for one client process.
        first, second = (Trainer(model=torch.nn.Linear(2, 2)) for _ in range(2))
        spent = [train(first, 2, 1), train(second, 2, 2), train(first, 2, 3)]
        assert train(first, 1, 3) == spent[0]
        # Resuming starts new processes in the same session.
        spent.append(train(Trainer(model=torch.nn.Linear(2, 2)), 2, 4))
        assert 0 < spent[0] and all(a < b for a, b in zip(spent, spent[1:]))
        assert spent[-1] == pytest.approx(config.dp_epsilon, abs=0.01)

        monkeypatch.setitem(Config().params, "session_id", "second-run")
        assert train(Trainer(model=torch.nn.Linear(2, 2)), 2, 1) == spent[0]


@pytest.mark.parametrize(
    ("rounds", "attempt", "rows"),
    [(1, 2, 16), (1, 1, 16), (2, 1, 12), (2, 2, 372)],
    ids=["extend-on-resume", "lost-reply", "rollback-after-deletion", "rounded-rate"],
)
def test_refuse_whole_private_round(temp_config, rounds, attempt, rows):
    """Compare the forecast with the cost of a real round on another client."""
    import json
    from pathlib import Path

    from opacus.accountants import RDPAccountant

    from plato.algorithms.private_state import private_state_path
    from plato.trainers.diff_privacy import Trainer

    torch.manual_seed(17)
    config = temp_config.trainer
    config.update(
        rounds=rounds,
        epochs=2,
        batch_size=4,
        max_physical_batch_size=2,
        dp_epsilon=50,
        dp_delta=1e-5,
    )
    # With 372 rows Opacus turns 93 input batches into 92 logical steps.
    size = max(rows, 16)
    data = TensorDataset(torch.randn(size, 2), torch.arange(size) % 2)
    first = Trainer(model=torch.nn.Linear(2, 2))
    first.set_client_id(7)
    for number in range(1, rounds + 1):
        first.current_round = number
        first.train(data, range(16))
    path = Path(private_state_path("diff_privacy", 7, "accountant", suffix=".json"))
    saved = path.read_bytes()
    account = RDPAccountant()
    account.load_state_dict(json.loads(saved))
    spent = account.get_epsilon(config.dp_delta)

    config.rounds = max(rounds, attempt)
    worker = Trainer(model=torch.nn.Linear(2, 2))
    worker.set_client_id(2)
    worker.current_round = attempt
    worker.train(data, range(rows))
    assert isinstance(worker.optimizer_strategy, DPOptimizerStrategy)
    engine = worker.optimizer_strategy.privacy_engine
    assert engine is not None
    account.history.extend(engine.accountant.history)
    projected = account.get_epsilon(config.dp_delta)
    assert spent <= config.dp_epsilon < projected

    worker.set_client_id(7)
    original = {k: v.clone() for k, v in worker.require_model().state_dict().items()}
    saved_inode = path.stat().st_ino
    with pytest.raises(ValueError) as error:
        worker.train(data, range(rows))
    message = str(error.value)
    assert "Client #7" in message and f"{spent:.6f}" in message
    assert f"{projected:.6f}" in message and "dp_epsilon=50" in message
    assert "resume" in message and "higher" in message
    assert path.read_bytes() == saved
    assert path.stat().st_ino == saved_inode
    assert not hasattr(worker.model, "autograd_grad_sample_hooks")
    for key, value in worker.require_model().state_dict().items():
        assert torch.equal(value, original[key])


def test_private_round_can_spend_exactly_the_budget(temp_config):
    """Use a target equal to the first upper bound in the Opacus noise search."""
    from opacus.accountants import RDPAccountant

    from plato.trainers.diff_privacy import Trainer

    account = RDPAccountant()
    account.step(noise_multiplier=20.0, sample_rate=1.0)
    budget = account.get_epsilon(delta=1e-5)
    temp_config.trainer.update(dp_epsilon=budget, dp_delta=1e-5)
    trainer = Trainer(model=torch.nn.Linear(2, 2))
    trainer.train(TensorDataset(torch.eye(2), torch.arange(2)), [0, 1])
    assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
    engine = trainer.optimizer_strategy.privacy_engine
    assert engine is not None and engine.get_epsilon(1e-5) == budget


def test_higher_budget_keeps_old_spend_and_limits_new_rounds(temp_config):
    from plato.trainers.diff_privacy import Trainer

    torch.manual_seed(17)
    config = temp_config.trainer
    config.update(rounds=1, dp_epsilon=50, dp_delta=1e-5)
    data = TensorDataset(torch.randn(16, 2), torch.arange(16) % 2)
    trainer = Trainer(model=torch.nn.Linear(2, 2))
    trainer.set_client_id(1)
    trainer.current_round = 1
    trainer.train(data, range(16))
    config.update(rounds=2, dp_epsilon=100)
    trainer.current_round = 2
    trainer.train(data, range(16))
    assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
    engine = trainer.optimizer_strategy.privacy_engine
    assert engine is not None
    old, new = engine.accountant.history
    assert old[0] > new[0] and old[1:] == new[1:] == (1 / 8, 8)
    assert 50 < engine.get_epsilon(config.dp_delta) <= 100
    config.rounds = 3
    trainer.current_round = 3
    with pytest.raises(ValueError, match="dp_epsilon=100"):
        trainer.train(data, range(16))


def test_private_client_reports_distinct_count_but_keeps_loss_local(temp_config):
    """Report the unpadded aggregation weight without the raw training loss."""
    import asyncio
    from types import SimpleNamespace

    from plato.algorithms.fedavg import Algorithm
    from plato.clients.strategies.base import ClientContext
    from plato.clients.strategies.defaults import DefaultTrainingStrategy
    from plato.samplers.iid import Sampler
    from plato.trainers import registry

    torch.manual_seed(12)
    temp_config.trainer.type = "diff_privacy"
    # Two clients with 12 samples each need 24, but only 16 records exist.
    temp_config.data.partition_size = 12
    data = TensorDataset(torch.randn(16, 2), torch.arange(16) % 2)
    context = ClientContext()
    context.client_id = context.current_round = 1
    context.trainset = data
    context.sampler = Sampler(SimpleNamespace(get_train_set=lambda: data), 1, False)
    assert context.sampler.num_samples() == 12
    context.trainer = registry.get(model=torch.nn.Linear(2, 2))
    context.trainer.set_client_id(1)
    context.algorithm = Algorithm(context.trainer)

    report, _ = asyncio.run(DefaultTrainingStrategy().train(context))

    assert report.num_samples == len(set(context.sampler.subset_indices)) == 8
    assert context.trainer.run_history.get_latest_metric("train_loss") is not None
    assert not hasattr(report, "train_loss")


def test_dp_actual_time_snapshot_writer_to_plain_urgent_reader(tmp_path):
    """Epoch snapshots retain plain keys while both private epochs update."""
    from pathlib import Path

    from plato.config import Config
    from plato.serialization.safetensor import deserialize_tree
    from plato.trainers.diff_privacy import Trainer
    from tests.integration.utils import build_minimal_config, configure_environment

    config = build_minimal_config(trainer_type="diff_privacy", model_name="org/model")
    config["trainer"].update(batch_size=4, epochs=2, max_physical_batch_size=2)
    config["server"]["request_update"] = True
    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(21)
        trainer = Trainer(model=torch.nn.Linear(2, 2))
        assert isinstance(trainer.model, torch.nn.Linear)
        assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
        trainer.set_client_id(7)
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        data = TensorDataset(torch.randn(16, 2), torch.arange(16) % 2)
        trainer.train_model(
            {**config["trainer"], "run_id": "dp-snapshot"}, data, list(range(16))
        )
        snapshots = list(Path(Config().params["model_path"]).glob("7_*.safetensors"))
        assert len(snapshots) == 2
        for path in snapshots:
            assert set(deserialize_tree(path.read_bytes())) == {"weight", "bias"}
        assert isinstance(trainer.model, torch.nn.Linear)
        historical = trainer.obtain_model_at_time(7, float("inf"))
        for name, value in historical.state_dict().items():
            torch.testing.assert_close(value, trainer.model.state_dict()[name])
        assert trainer.model_state_dict is None
        assert not hasattr(trainer.model, "autograd_grad_sample_hooks")
        assert trainer.optimizer_strategy.privacy_engine is not None
        history = trainer.optimizer_strategy.privacy_engine.accountant.history
        assert sum(item[2] for item in history) == 8


@pytest.mark.slow
def test_actual_spawned_dp_rounds_save_accounting_and_isolate_clients(tmp_path):
    import json
    from pathlib import Path

    from plato.config import Config
    from plato.trainers.diff_privacy import Trainer
    from tests.integration.utils import build_minimal_config, configure_environment

    config = build_minimal_config(trainer_type="diff_privacy", rounds=2)
    config["trainer"].update(
        batch_size=4, epochs=1, max_physical_batch_size=2, max_concurrency=1,
    )
    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(7)
        trainer = Trainer(model=torch.nn.Linear(2, 2))
        assert isinstance(trainer.model, torch.nn.Linear)
        assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        Config().params["session_id"] = "run"
        trainer.set_client_id(1)
        dataset = TensorDataset(torch.randn(16, 2), torch.arange(16) % 2)

        def steps(client_id=1):
            path = Path(
                Config().params["model_path"],
                f"private/run/diff_privacy/lenet5_{client_id}_accountant.json",
            )
            return sum(entry[2] for entry in json.loads(path.read_text())["history"])

        for expected_steps in (4, 8):
            before = {
                key: value.clone() for key, value in trainer.model.state_dict().items()
            }
            trainer.train(dataset, list(range(16)))
            assert isinstance(trainer.model, torch.nn.Linear)
            assert steps() == expected_steps
            assert not hasattr(trainer.model, "autograd_grad_sample_hooks")
            assert any(
                not torch.equal(value, before[key])
                for key, value in trainer.model.state_dict().items()
            )
            trainer.save_model()
            trainer.load_model()
            assert set(trainer.model.state_dict()) == {"weight", "bias"}
        trainer.set_client_id(2)
        trainer.train(dataset, list(range(16)))
        assert (steps(1), steps(2)) == (8, 4)
        trainer.set_client_id(1)
        with pytest.raises(ValueError, match=r"Client #1.*dp_epsilon.*resume"):
            trainer.train(dataset, list(range(16)))
        assert (steps(1), steps(2)) == (8, 4)


class _FakePlatoSampler:
    """Minimal stub to mimic Plato sampler behaviour with subset indices."""

    def __init__(self, indices):
        self.subset_indices = indices

    def get(self):
        return SubsetRandomSampler(self.subset_indices)


def _collect_dataset_indices(loader):
    """Utility to gather indices from batches for assertions."""
    collected = []
    for values, _ in loader:
        collected.extend(values.tolist())
    return sorted(collected)


def test_dp_strategy_drops_repeated_records_from_plato_sampler(caplog):
    """Padding must not give a record multiple chances of Poisson selection."""
    dataset = TensorDataset(torch.arange(10), torch.arange(10))
    sampler = _FakePlatoSampler([1, 3, 5, 7, 1, 3])
    context = TrainingContext()

    loader = DPDataLoaderStrategy().create_train_loader(
        dataset, sampler, batch_size=2, context=context
    )

    assert _collect_dataset_indices(loader) == [1, 3, 5, 7]
    assert context.state["num_samples"] == 4
    assert len(loader) == 2
    assert "Dropped 2 repeated indices" in caplog.text


def test_dp_strategy_handles_torch_sampler_directly():
    """DP data loader should accept native PyTorch samplers."""
    dataset = TensorDataset(torch.arange(8), torch.arange(8))
    torch_sampler = SubsetRandomSampler([0, 2, 4, 6])
    context = TrainingContext()

    loader = DPDataLoaderStrategy().create_train_loader(
        dataset, torch_sampler, batch_size=2, context=context
    )

    assert _collect_dataset_indices(loader) == [0, 2, 4, 6]


def test_actual_dp_consecutive_training_exchange_checkpoint_and_accounting(tmp_path):
    """Real Opacus rounds retain accounting and remove wrapper hooks/keys."""
    from plato.algorithms.fedavg import Algorithm
    from plato.trainers.diff_privacy import Trainer
    from tests.integration.utils import build_minimal_config, configure_environment

    config = build_minimal_config(trainer_type="diff_privacy", rounds=2)
    config["trainer"].update(batch_size=4, epochs=1, max_physical_batch_size=2)
    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(17)
        trainer = Trainer(model=torch.nn.Linear(2, 2))
        assert isinstance(trainer.model, torch.nn.Linear)
        assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        dataset = TensorDataset(torch.randn(16, 2), torch.arange(16) % 2)
        run = {**config["trainer"], "run_id": "dp"}
        initial = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        engine = None
        for round_id in (1, 2):
            before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
            trainer.train_model(run, dataset, list(range(16)))
            assert isinstance(trainer.model, torch.nn.Linear)
            assert isinstance(trainer.context.model, torch.nn.Linear)
            assert trainer.context.model is trainer.model
            assert not hasattr(trainer.model, "autograd_grad_sample_hooks")
            current = trainer.model.state_dict()
            assert set(current) == set(initial)
            assert any(not torch.equal(before[k], current[k]) for k in current)
            actual_engine = trainer.optimizer_strategy.privacy_engine
            assert actual_engine is not None
            if engine is not None:
                assert actual_engine is engine
            engine = actual_engine
            assert sum(entry[2] for entry in engine.accountant.history) == round_id * 4
            exchanged = Algorithm(trainer).extract_weights()
            assert set(exchanged) == set(initial)
            # A client with do_test enabled evaluates between local silo rounds.
            trainer.test(dataset)
            trainer.save_model()
            with torch.no_grad():
                trainer.model.weight.add_(100)
            trainer.load_model()
            for key, value in trainer.model.state_dict().items():
                torch.testing.assert_close(value, exchanged[key])


def test_private_training_resumes_after_epoch_end_evaluation(temp_config):
    """Testing the wrapped model must not disable the next epoch's gradient hooks."""
    from plato.callbacks.trainer import TrainerCallback
    from plato.trainers.diff_privacy import Trainer

    data = TensorDataset(torch.eye(2), torch.arange(2))
    training_modes = []

    class Evaluate(TrainerCallback):
        def on_train_epoch_start(self, trainer, config, **kwargs):
            training_modes.append(trainer.model.training)

        def on_train_epoch_end(self, trainer, config, **kwargs):
            trainer.test(data)

    temp_config.trainer.epochs = 2
    trainer = Trainer(model=torch.nn.Linear(2, 2), callbacks=[Evaluate()])
    trainer.train(data, [0, 1])
    assert training_modes == [True, True]


def test_actual_dp_physical_batches_only_report_real_updates_and_cleanup(tmp_path):
    """Observe the underlying optimizer and accountant under memory splitting."""
    from opacus.optimizers import DPOptimizer

    from plato.callbacks.trainer import TrainerCallback
    from plato.trainers.diff_privacy import Trainer
    from tests.integration.utils import build_minimal_config, configure_environment

    class Observe(TrainerCallback):
        def __init__(self):
            self.physical_batches = 0
            self.actual_updates = 0
            self.reported_updates = 0
            self.samples = 0
            self.interrupt = False

        def on_train_epoch_start(self, trainer, config, **kwargs):
            assert isinstance(trainer.optimizer, DPOptimizer)
            base_optimizer = trainer.optimizer.original_optimizer
            original = base_optimizer.step

            def observed_step(*args, **kwargs):
                self.actual_updates += 1
                return original(*args, **kwargs)

            base_optimizer.step = observed_step

        def on_train_step_start(self, trainer, config, batch=None, **kwargs):
            self.physical_batches += 1

        def on_train_step_end(self, trainer, config, batch=None, loss=None, **kwargs):
            assert trainer.context.state["optimizer_step_completed"] is True
            assert trainer.optimizer._is_last_step_skipped is False
            self.reported_updates += 1
            if self.interrupt:
                raise RuntimeError("interrupt DP after real update")

    config = build_minimal_config(trainer_type="diff_privacy", rounds=3)
    config["trainer"].update(batch_size=4, epochs=1, max_physical_batch_size=2)
    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(17)
        observer = Observe()
        trainer = Trainer(model=torch.nn.Linear(2, 2), callbacks=[observer])
        assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        data = TensorDataset(torch.randn(16, 2), torch.arange(16) % 2)
        run = {**config["trainer"], "run_id": "dp-count"}
        trainer.train_model(run, data, list(range(16)))
        assert trainer.optimizer_strategy.privacy_engine is not None
        history = trainer.optimizer_strategy.privacy_engine.accountant.history
        assert observer.physical_batches > 4
        assert observer.actual_updates == observer.reported_updates == 4
        assert sum(entry[2] for entry in history) == 4
        observer.interrupt = True
        with pytest.raises(RuntimeError, match="interrupt DP"):
            trainer.train_model(run, data, list(range(16)))
        assert not hasattr(trainer.model, "autograd_grad_sample_hooks")
        assert isinstance(trainer.model, torch.nn.Linear)
        assert isinstance(trainer.context.model, torch.nn.Linear)
        assert trainer.context.model is trainer.model
        assert sum(entry[2] for entry in history) == 5
        observer.interrupt = False
        trainer.train_model(run, data, list(range(16)))
        assert sum(entry[2] for entry in history) == 9


@pytest.mark.parametrize("schedule", ["ReduceLROnPlateau", "timm"])
@pytest.mark.parametrize("warmup", [False, True])
def test_private_trainer_refuses_plateau_before_the_first_step(
    temp_config, schedule, warmup
):
    """Loss cannot steer the next private step outside the privacy account."""
    from plato.trainers.diff_privacy import Trainer
    from plato.trainers.strategies.lr_scheduler import WarmupSchedulerStrategy

    temp_config.trainer.lr_scheduler = schedule
    if schedule == "timm":
        temp_config.parameters.learning_rate = {"sched": "plateau"}
    trainer = Trainer(model=torch.nn.Linear(2, 2))
    if warmup:
        trainer.lr_scheduler_strategy = WarmupSchedulerStrategy(
            1, 0.0001, trainer.lr_scheduler_strategy
        )
    data = TensorDataset(torch.randn(8, 2), torch.arange(8) % 2)
    with pytest.raises(ValueError, match="Plateau.*private"):
        trainer.train(data, list(range(8)))
    assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
    engine = trainer.optimizer_strategy.privacy_engine
    assert engine is not None and not engine.accountant.history


def test_private_progress_log_omits_batch_loss(temp_config, caplog):
    from plato.trainers.diff_privacy import Trainer

    trainer = Trainer(model=torch.nn.Linear(2, 2))
    trainer.set_client_id(1)
    with caplog.at_level(logging.INFO):
        trainer.train(TensorDataset(torch.eye(2), torch.arange(2)), [0, 1])
    assert "cumulative epsilon" in caplog.text
    assert "Loss:" not in caplog.text


def test_private_worker_and_epoch_snapshots_keep_loss_in_memory(temp_config, tmp_path):
    from pathlib import Path

    from plato.config import Config
    from plato.trainers.diff_privacy import Trainer
    from plato.trainers.tracking import RunHistory

    temp_config.server.request_update = True
    temp_config.trainer.epochs = 2
    trainer = Trainer(model=torch.nn.Linear(2, 2))
    trainer.set_client_id(1)
    trainer.train(TensorDataset(torch.eye(2), torch.arange(2)), [0, 1])
    trainer.save_model("worker.safetensors", str(tmp_path))
    assert len(trainer.run_history.get_metric_values("train_loss")) == 2
    epochs = list(Path(Config().params["model_path"]).glob("1_*.safetensors.pkl"))
    assert len(epochs) == 2
    for path in [tmp_path / "worker.safetensors.pkl", *epochs]:
        assert path.is_file()
        history = RunHistory()
        history.load(str(path))
        assert "train_loss" not in history.get_metric_names()


def test_empty_private_batches_count_as_steps_but_have_no_loss(
    temp_config, monkeypatch
):
    from opacus.utils.uniform_sampler import UniformWithReplacementSampler

    from plato.callbacks.trainer import TrainerCallback
    from plato.trainers.diff_privacy import Trainer

    losses = []

    class Observe(TrainerCallback):
        def on_train_step_end(self, trainer, config, batch=None, loss=None, **kwargs):
            assert loss is not None
            losses.append(loss.item())
            assert all(torch.isfinite(p).all() for p in trainer.model.parameters())

    def draw_batches(self):
        yield from ([0], [], [1, 2, 3], [])

    monkeypatch.setattr(UniformWithReplacementSampler, "__iter__", draw_batches)
    torch.manual_seed(9)
    temp_config.trainer.update(type="diff_privacy", epochs=1, batch_size=2)
    trainer = Trainer(model=torch.nn.Linear(2, 2), callbacks=[Observe()])
    data = TensorDataset(torch.randn(8, 2), torch.arange(8) % 2)
    trainer.train(data, list(range(8)))

    assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
    engine = trainer.optimizer_strategy.privacy_engine
    assert engine is not None
    assert sum(entry[2] for entry in engine.accountant.history) == len(losses) == 4
    assert trainer.context.state["last_loss"] == losses[2]
    expected = (losses[0] + 3 * losses[2]) / 4
    average = trainer.run_history.get_latest_metric("train_loss")
    assert average == pytest.approx(expected)


def test_dp_memory_splitting_matches_logical_batch_parameter_reference():
    """All fixed samples contribute once, with real clipping and accountant steps."""
    import copy

    from opacus import GradSampleModule, PrivacyEngine
    from opacus.utils.batch_memory_manager import BatchMemoryManager
    from torch.utils.data import DataLoader

    from plato.trainers.diff_privacy import DPTrainingStepStrategy

    torch.manual_seed(29)
    reference = torch.nn.Linear(2, 2)
    split_model = copy.deepcopy(reference)
    dataset = TensorDataset(torch.randn(8, 2), torch.arange(8) % 2)
    context = TrainingContext()
    context.device = torch.device("cpu")
    results = []
    for model, physical_size in ((reference, 4), (split_model, 2)):
        engine = PrivacyEngine(accountant="rdp", secure_mode=False)
        private_result = engine.make_private(
            module=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            data_loader=DataLoader(dataset, batch_size=4), noise_multiplier=0.,
            max_grad_norm=1., poisson_sampling=False,
        )
        assert len(private_result) == 3
        private_model, optimizer, loader = private_result
        assert isinstance(private_model, GradSampleModule)
        flags = []
        observed_samples = 0
        with BatchMemoryManager(data_loader=loader, max_physical_batch_size=physical_size,
                                optimizer=optimizer) as batches:
            for examples, labels in batches:
                DPTrainingStepStrategy().training_step(
                    private_model, optimizer, examples, labels,
                    torch.nn.functional.cross_entropy, context,
                )
                flags.append(context.state["optimizer_step_completed"])
                observed_samples += len(labels)
        assert observed_samples == 8
        assert sum(entry[2] for entry in engine.accountant.history) == 2
        results.append(flags)
        private_model.to_standard_module()
    assert results == [[True, True], [False, True, False, True]]
    for actual, expected in zip(split_model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


def test_cifar10_resnet18_private_step():
    """Opacus can backpropagate through the shipped ResNet residual blocks."""
    from pathlib import Path

    from plato.config import TomlConfigLoader
    from plato.trainers import registry
    from tests.integration.utils import configure_environment

    root = Path(__file__).resolve().parents[2]
    path = root / "configs/CIFAR10/fedavg_resnet18_dp.toml"
    config = TomlConfigLoader(path).load()
    with configure_environment(config):
        torch.manual_seed(7)
        trainer = registry.get()
        trainer.set_client_id(1)
        assert isinstance(trainer.model, torch.nn.Module)
        before = trainer.model.state_dict()["conv1.weight"].clone()
        data = TensorDataset(torch.randn(2, 3, 32, 32), torch.tensor([1, 9]))

        trainer.train_model(config["trainer"], data, range(len(data)))

        assert isinstance(trainer.optimizer_strategy, DPOptimizerStrategy)
        engine = trainer.optimizer_strategy.privacy_engine
        assert engine is not None
        assert sum(entry[2] for entry in engine.accountant.history) == 1
        after = trainer.model.state_dict()["conv1.weight"]
        assert torch.isfinite(after).all()
        assert not torch.equal(before, after)
