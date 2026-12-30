"""Public SSL worker state and frozen-feature regressions, core dependencies."""

import copy
import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from plato.algorithms.private_state import PrivateState
from plato.callbacks.trainer import TrainerCallback
from plato.config import Config
from plato.trainers.self_supervised_learning import Trainer
from tests.integration.utils import build_minimal_config, configure_environment
from tests.trainers.test_ssl_training_contract import EncoderModel


def personal_config(*, spawn=False):
    config = build_minimal_config(
        trainer_type="self_supervised_learning", model_name="org/model"
    )
    config["trainer"].update(batch_size=2, loss_criterion="MSELoss")
    if spawn:
        config["trainer"]["max_concurrency"] = 1
    config["algorithm"]["personalization"] = {
        "model_name": "linear_mlp",
        "model_type": "general_multilayer",
        "batch_size": 2,
        "epochs": 1,
        "optimizer": "SGD",
        "lr_scheduler": "ConstantLR",
        "loss_criterion": "CrossEntropyLoss",
    }
    config["parameters"]["personalization"] = {
        "model": {"num_classes": 2},
        "optimizer": {"lr": 0.1},
        "learning_rate": {"factor": 1.0, "total_iters": 1},
    }
    return config


def test_personalization_head_starts_its_own_schedule():
    config = personal_config()
    config["trainer"].update(rounds=10, global_lr_scheduler=True)
    config["algorithm"]["personalization"].update(epochs=5, lr_scheduler="StepLR")
    head = config["parameters"]["personalization"]
    head["optimizer"]["lr"] = 0.01
    head["learning_rate"] = {"step_size": 10, "gamma": 0.1}
    rates = []

    class Recorder(TrainerCallback):
        def on_train_step_start(self, trainer, config, batch, **kwargs):
            rates.append(trainer.optimizer.param_groups[0]["lr"])

    with configure_environment(config):
        trainer = Trainer(model=EncoderModel(), callbacks=[Recorder()])
        trainer.current_round = 11
        data = TensorDataset(torch.eye(2), torch.tensor([0, 1]))
        trainer.train_model({**config["trainer"], "run_id": "head"}, data, [0, 1])
    assert rates == pytest.approx([0.01] * 5)


def _head_rates(schedule, params, *, base=None):
    """Return the rate of each of five epochs of the personalization head."""
    config = personal_config()
    config["trainer"].update(rounds=10, epochs=1, **(base or {}))
    head = config["algorithm"]["personalization"]
    head.update(epochs=5, lr_scheduler=schedule)
    if schedule is None:
        del head["lr_scheduler"]
        del config["parameters"]["personalization"]["learning_rate"]
    else:
        config["parameters"]["personalization"]["learning_rate"] = params
    rates = []

    class Recorder(TrainerCallback):
        def on_train_step_start(self, trainer, config, batch, **kwargs):
            rates.append(trainer.optimizer.param_groups[0]["lr"])

    with configure_environment(config):
        trainer = Trainer(model=EncoderModel(), callbacks=[Recorder()])
        trainer.current_round = 11
        data = TensorDataset(torch.eye(2), torch.tensor([0, 1]))
        trainer.train(data, [0, 1])
    return rates


@pytest.mark.parametrize(
    "base", [{}, {"global_lr_scheduler": True, "lr_scheduler": "ConstantLR"}]
)
def test_cosine_schedule_of_the_head_covers_its_own_epochs(base):
    rates = _head_rates("CosineAnnealingLR", {}, base=base)
    expected = [0.05 * (1 + math.cos(math.pi * epoch / 5)) for epoch in range(5)]
    assert rates == pytest.approx(expected)


@pytest.mark.parametrize("base", [{}, {"global_lr_scheduler": True}])
def test_plateau_schedule_of_the_head(base):
    # No loss falls by 100, so every epoch after the first one is a bad one.
    params = {"patience": 0, "threshold": 100.0, "threshold_mode": "abs", "factor": 0.5}
    rates = _head_rates("ReduceLROnPlateau", params, base=base)
    assert rates == pytest.approx([0.1, 0.1, 0.05, 0.025, 0.0125])


def test_head_without_a_schedule_keeps_its_rate():
    assert _head_rates(None, None) == pytest.approx([0.1] * 5)


def test_encoder_trains_without_a_schedule():
    config = personal_config()
    with configure_environment(config):
        trainer = Trainer(model=EncoderModel())
        trainer.current_round = 1
        trainer.context.config = config["trainer"]
        optimizer = torch.optim.SGD(EncoderModel().parameters(), lr=0.1)
        schedule = trainer.lr_scheduler_strategy
        assert schedule.create_scheduler(optimizer, trainer.context) is None


@pytest.mark.slow
def test_ssl_public_spawn_returns_private_head_and_isolates_identity(tmp_path):
    config = personal_config(spawn=True)
    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(15)
        trainer = Trainer(model=EncoderModel())
        template = copy.deepcopy(trainer.local_layers.state_dict())
        trainer.set_client_id(7)
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        assert trainer.model is not None
        trainer.current_round = 2
        encoder = copy.deepcopy(trainer.model.encoder.state_dict())
        reference = copy.deepcopy(trainer.local_layers)
        data = TensorDataset(torch.ones(4, 2), torch.zeros(4, dtype=torch.int64))
        with torch.no_grad():
            features = trainer.model.encoder(torch.ones(2, 2))
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        for _ in range(2):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                reference(features), torch.zeros(2, dtype=torch.int64)
            )
            loss.backward()
            optimizer.step()
        # Repeating the final assignment trains the same head from scratch.
        for _ in range(2):
            trainer.train(data, [0, 1, 2, 3])
            for name, value in trainer.local_layers.state_dict().items():
                torch.testing.assert_close(value, reference.state_dict()[name])
            for name, value in trainer.model.encoder.state_dict().items():
                torch.testing.assert_close(value, encoder[name])
        root = Path(Config().params["model_path"]) / "private/ssl"
        assert len(list(root.rglob("personalization.safetensors"))) == 1
        trainer.set_client_id(8)
        torch.testing.assert_close(trainer.local_layers.state_dict(), template)
        trainer.set_client_id(7)
        torch.testing.assert_close(trainer.local_layers.state_dict(), template)


def test_a_new_run_starts_from_an_untrained_head(tmp_path):
    config = personal_config()

    def client(run, session):
        run.params["session_id"] = session
        torch.manual_seed(15)
        trainer = Trainer(model=EncoderModel())
        untrained = copy.deepcopy(trainer.local_layers.state_dict())
        trainer.set_client_id(7)
        return trainer, untrained

    with configure_environment(config, runtime_root=tmp_path) as run:
        trainer, untrained = client(run, "first")
        # Give the regular visit a distinctive head from another worker.
        previous = {name: value + 1 for name, value in untrained.items()}
        trainer.context.current_round = 1
        PrivateState("ssl", trainer.context).save({"strategy": previous})

        def start_final(session):
            restored, _ = client(run, session)
            restored.current_round = 2
            data = TensorDataset(torch.ones(4, 2), torch.zeros(4, dtype=torch.int64))
            restored.train_model(config["trainer"], data, [])
            return restored.local_layers.state_dict()

        torch.testing.assert_close(start_final("first"), previous)
        torch.testing.assert_close(start_final("second"), untrained)


def test_personalized_accuracy_uses_the_head_trained_in_a_worker(tmp_path):
    config = personal_config(spawn=True)
    config["algorithm"]["personalization"]["epochs"] = 5
    config["parameters"]["personalization"]["optimizer"]["lr"] = 1.0
    # The head trains on the first four samples. The nearest neighbour of every
    # test image is the last one, which has the other label.
    reference = TensorDataset(
        torch.tensor([[1.0, 1.0]] * 4 + [[1.1, 1.1]]), torch.tensor([1, 1, 1, 1, 0])
    )
    testset = TensorDataset(torch.full((2, 2), 1.1), torch.tensor([1, 1]))
    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(15)
        trainer = Trainer(model=EncoderModel())
        trainer.set_client_id(7)
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        trainer.set_personalized_datasets(reference, testset)
        trainer.current_round = 1
        assert trainer.test_model(config["trainer"], testset) == 0.0
        trainer.current_round = 2
        # The untrained head is wrong too, so only the trained one scores 1.
        assert trainer.test_model(config["trainer"], testset) == 0.0
        trainer.train(reference, [0, 1, 2, 3])
        assert trainer.test(testset) == 1.0


@pytest.mark.parametrize("interrupted", [False, True])
def test_ssl_personalization_freezes_encoder_buffers_gradients_and_preserves_modes(
    tmp_path, interrupted
):
    config = personal_config()
    with configure_environment(config, runtime_root=tmp_path):
        model = EncoderModel()
        class FeatureEncoder(torch.nn.Sequential):
            encoding_dim: int = 2

        model.encoder = FeatureEncoder(
            torch.nn.Linear(2, 2),
            torch.nn.BatchNorm1d(2),
            torch.nn.Dropout(0.5),
        )
        trainer = Trainer(model=model)
        trainer.set_client_id(7)
        trainer.current_round = 2
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        assert trainer.model is not None
        before = copy.deepcopy(model.encoder.state_dict())
        requires_grad = [
            parameter.requires_grad for parameter in model.encoder.parameters()
        ]
        # Old encoder gradients must not survive a head-only run.
        for parameter in model.encoder.parameters():
            parameter.grad = torch.ones_like(parameter)
        data = TensorDataset(torch.ones(4, 2), torch.zeros(4, dtype=torch.int64))
        if interrupted:

            def fail(*_):
                raise RuntimeError("interrupted SSL head update")

            setattr(trainer.loss_strategy, "compute_loss", fail)
            with pytest.raises(RuntimeError, match="interrupted SSL"):
                trainer.train_model(
                    {**config["trainer"], "run_id": "head"}, data, [0, 1, 2, 3]
                )
        else:
            trainer.train_model(
                {**config["trainer"], "run_id": "head"}, data, [0, 1, 2, 3]
            )
        for name, value in model.encoder.state_dict().items():
            torch.testing.assert_close(value, before[name])
        assert all(parameter.grad is None for parameter in model.encoder.parameters())
        assert [
            parameter.requires_grad for parameter in model.encoder.parameters()
        ] == requires_grad
        assert all(module.training for module in model.encoder.modules())


def test_rejected_ssl_head_does_not_replace_the_previous_attempt(tmp_path):
    from tests.trainers.test_private_rounds import Reject, private_files

    config = personal_config()
    with configure_environment(config, runtime_root=tmp_path) as run:
        run.params["session_id"] = "heads"
        for label, callbacks in enumerate(([], [Reject])):
            # A rejected attempt would write a different classifier if published.
            data = TensorDataset(torch.ones(4, 2), torch.full((4,), label))
            torch.manual_seed(15)
            trainer = Trainer(model=EncoderModel(), callbacks=callbacks)
            trainer.set_client_id(7)
            trainer.current_round = 2
            if callbacks:
                before = private_files(tmp_path)
                assert before
                with pytest.raises(OSError, match="rejected result"):
                    trainer.train(data, [0, 1, 2, 3])
                assert private_files(tmp_path) == before
            else:
                trainer.train(data, [0, 1, 2, 3])
