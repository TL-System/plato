"""Real Lightly checks run explicitly with the Calibre workspace dependencies."""

import copy
import importlib
from pathlib import Path

import numpy as np
import pytest
import torch
from lightly.transforms import SimCLRTransform
from torch.utils.data import TensorDataset
from torchvision import transforms
from torchvision.datasets import FakeData

from plato.callbacks.trainer import TrainerCallback
from plato.config import TomlConfigLoader
from plato.datasources.self_supervised_learning import CIFAR10_NORMALIZE, get_transforms
from plato.trainers import loss_criterion
from plato.trainers.strategies.base import TrainingContext
from tests.integration.utils import configure_environment

SSL = Path(__file__).resolve().parents[2] / "examples" / "ssl"


class FeatureEncoder(torch.nn.Sequential):
    encoding_dim: int = 4


@pytest.fixture(
    params=[
        ("simclr", "SimCLRModel"),
        ("byol", "BYOLModel"),
        ("fedema", "BYOLModel"),
        ("calibre", "CalibreNet"),
    ],
    ids=lambda item: item[0],
)
def ssl_example(request, monkeypatch):
    method, name = request.param
    config = TomlConfigLoader(SSL / f"configs/{method}_CIFAR10_resnet18.toml").load()
    monkeypatch.syspath_prepend(str(SSL / method))
    return config, getattr(importlib.import_module(f"{method}_model"), name)


def test_shipped_ssl_encoder_preserves_cifar_resolution(ssl_example):
    config, model = ssl_example
    with configure_environment(config), torch.no_grad():
        encoder = model().encoder.eval()
        images = torch.zeros(2, 3, 32, 32)
        assert encoder.conv1.kernel_size == (3, 3)
        assert encoder.conv1.stride == (1, 1)
        assert isinstance(encoder.maxpool, torch.nn.Identity)
        assert encoder.conv1(images).shape[-2:] == (32, 32)
        assert encoder(images).shape == (2, 512)


def test_encoder_setting_overrides_the_dataset(ssl_example):
    config, model = ssl_example
    config["data"]["datasource"] = "CIFAR10"
    config["parameters"]["encoder"] = {"datasource": "ImageNet"}
    with configure_environment(config):
        encoder = model().encoder
        assert encoder.conv1.kernel_size == (7, 7)
        assert isinstance(encoder.maxpool, torch.nn.MaxPool2d)


def test_shipped_ssl_views_use_cifar_augmentations(ssl_example):
    config, _ = ssl_example
    image, _ = FakeData(1, (3, 32, 32))[0]

    def views(transform):
        torch.manual_seed(17)
        np.random.seed(17)
        return transform(image)

    reference = SimCLRTransform(
        input_size=32, cj_strength=0.5, gaussian_blur=0.0, normalize=CIFAR10_NORMALIZE
    )
    with configure_environment(config):
        actual = get_transforms()["train_transform"]
        torch.testing.assert_close(views(actual), views(reference))


@pytest.mark.parametrize("method", ["byol", "fedema"])
def test_targets_follow_each_optimizer_step(monkeypatch, method):
    config = TomlConfigLoader(SSL / f"configs/{method}_CIFAR10_resnet18.toml").load()
    del config["trainer"]["max_concurrency"]
    config["trainer"].update(epochs=2, batch_size=4, rounds=2)
    monkeypatch.syspath_prepend(str(SSL / method))
    steps = []

    def weights(*modules):
        return torch.nn.utils.parameters_to_vector(
            p.detach() for module in modules for p in module.parameters()
        )

    class Recorder(TrainerCallback):
        def on_train_step_end(self, trainer, config, batch, loss, **kwargs):
            model = trainer.model
            online = weights(model.encoder, model.projector)
            target = weights(model.momentum_encoder, model.momentum_projector)
            steps.append((online, target))

    with configure_environment(config):
        torch.manual_seed(17)
        encoder = FeatureEncoder(torch.nn.Linear(8, 4))
        model = importlib.import_module(f"{method}_model").BYOLModel(encoder)
        trainer = importlib.import_module(f"{method}_trainer").Trainer(
            model=model, callbacks=[Recorder()]
        )
        expected = weights(model.encoder, model.projector)
        data = [([torch.randn(8), torch.randn(8)], 0) for _ in range(8)]
        for round_id in (1, 2):
            trainer.current_round = round_id
            trainer.train(data, list(range(8)))

    assert len(steps) == 8
    for step, (online, target) in enumerate(steps):
        # The BYOL reference implementation counts steps from zero across the run.
        momentum = 1 - 0.004 * (1 + np.cos(np.pi * step / len(steps))) / 2
        expected = momentum * expected + (1 - momentum) * online
        torch.testing.assert_close(target, expected, rtol=1e-6, atol=1e-7)


def test_simclr_backpropagates_through_both_views(monkeypatch):
    config = TomlConfigLoader(SSL / "configs/simclr_CIFAR10_resnet18.toml").load()
    monkeypatch.syspath_prepend(str(SSL / "simclr"))
    with configure_environment(config) as cfg:
        torch.manual_seed(17)
        model = importlib.import_module("simclr_model").SimCLRModel()
        views = [torch.randn(2, 3, 32, 32, requires_grad=True) for _ in range(2)]
        first, second = model(views)
        assert first.shape == second.shape == (2, cfg.trainer.projection_out_dim)
        loss = loss_criterion.get()(first, second)
        loss.backward()
        for view in views:
            assert view.grad is not None and torch.isfinite(view.grad).all()
            assert torch.count_nonzero(view.grad)


def test_registered_ssl_losses_are_available():
    for name in loss_criterion._SSL_LOSS_CRITERION_NAMES:
        assert issubclass(loss_criterion._resolve_loss_criterion(name), torch.nn.Module)


def test_calibre_regularizers_cluster_the_encodings(monkeypatch):
    config = TomlConfigLoader(SSL / "configs/calibre_CIFAR10_resnet18.toml").load()
    monkeypatch.syspath_prepend(str(SSL / "calibre"))
    with configure_environment(config):
        torch.manual_seed(17)
        np.random.seed(17)  # KMeans draws its initial centers from NumPy.
        strategy = importlib.import_module("calibre_trainer").CalibreLossStrategy()
        context = TrainingContext()
        strategy.setup(context)
        # Two images around each of the ten configured cluster centers.
        centers = torch.eye(10, 16).repeat(2, 1)
        encodings = [
            (centers + 0.01 * torch.randn(20, 16)).requires_grad_() for _ in range(2)
        ]
        projections = [torch.randn(20, 8, requires_grad=True) for _ in range(2)]
        loss = strategy.compute_loss(
            (encodings, projections), torch.zeros(20, dtype=torch.long), context
        )
        loss.backward()
        clustering = importlib.import_module("clustering")
        labels, _ = clustering.kmeans_clustering(torch.cat(encodings), n_clusters=10)
    # The four encodings around each center share a label that no other center has.
    labels = labels.view(4, 10)
    assert torch.equal(labels, labels[:1].expand(4, 10))
    assert labels[0].unique().numel() == 10
    # NTXentLoss reads only the projections, so an encoding gradient shows that
    # the cluster prototypes entered the loss.
    for view in encodings + projections:
        assert view.grad is not None and torch.isfinite(view.grad).all()
        assert torch.count_nonzero(view.grad)


def test_calibre_knn_score_repeats_on_a_fixed_model(monkeypatch):
    config = TomlConfigLoader(SSL / "configs/calibre_CIFAR10_resnet18.toml").load()
    monkeypatch.syspath_prepend(str(SSL / "calibre"))
    crop = transforms.Compose([transforms.RandomCrop(8, 4), transforms.ToTensor()])
    reference = FakeData(40, (3, 8, 8), transform=crop)
    testset = FakeData(40, (3, 8, 8), transform=transforms.ToTensor())
    with configure_environment(config):
        model = torch.nn.Module()
        model.encoder = torch.nn.Flatten()
        trainer = importlib.import_module("calibre_trainer").Trainer(model=model)
        trainer.set_personalized_datasets(reference, testset)
        scores = []
        for seed in range(3):
            torch.manual_seed(seed)
            scores.append(trainer.test_model({"batch_size": 8}, testset))
    # Without augmentation, each test image is its own nearest neighbour.
    assert scores == [1.0, 1.0, 1.0]


def test_calibre_knn_compares_with_every_training_image(monkeypatch):
    config = TomlConfigLoader(SSL / "configs/calibre_CIFAR10_resnet18.toml").load()
    monkeypatch.syspath_prepend(str(SSL / "calibre"))
    points = torch.arange(10.0).unsqueeze(1)
    # Test image i has the features and label of training image 9 - i.
    reference = TensorDataset(points, torch.arange(10))
    testset = TensorDataset(points.flip(0), torch.arange(10).flip(0))
    with configure_environment(config):
        model = torch.nn.Module()
        model.encoder = torch.nn.Flatten()
        trainer = importlib.import_module("calibre_trainer").Trainer(model=model)
        trainer.set_personalized_datasets(reference, testset)
        assert trainer.test_model({"batch_size": 4}, testset, [0, 1, 2]) == 1.0


def test_calibre_personalization_trains_only_the_classifier(monkeypatch, tmp_path):
    config = TomlConfigLoader(SSL / "configs/calibre_CIFAR10_resnet18.toml").load()
    del config["trainer"]["max_concurrency"]
    monkeypatch.syspath_prepend(str(SSL / "calibre"))
    with configure_environment(config, runtime_root=tmp_path) as cfg:
        torch.manual_seed(17)
        encoder = FeatureEncoder(torch.nn.Linear(8, 4), torch.nn.BatchNorm1d(4))
        model = torch.nn.Sequential()
        model.encoder = encoder
        trainer = importlib.import_module("calibre_trainer").Trainer(model=model)
        data = TensorDataset(torch.randn(20, 8), torch.arange(20) % 10)
        trainer.set_personalized_datasets(data, data)
        trainer.current_round = cfg.trainer.rounds + 1
        # Includes the batch normalization statistics.
        before = copy.deepcopy(encoder.state_dict())
        indices = torch.utils.data.SequentialSampler(data)
        trainer.train(data, indices)
        head = copy.deepcopy(trainer.local_layers.state_dict())
        trainer.train(data, indices)
        for name, value in encoder.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        torch.testing.assert_close(
            trainer.local_layers.state_dict(), head, rtol=0, atol=0
        )
        # Another client gets the classifier as it was before the training.
        trainer.set_client_id(trainer.client_id + 1)
        for name, value in trainer.local_layers.state_dict().items():
            assert not torch.equal(value, head[name])


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_calibre_classifier_returns_from_the_worker(monkeypatch, tmp_path, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("needs an Apple GPU")
    config = TomlConfigLoader(SSL / "configs/calibre_CIFAR10_resnet18.toml").load()
    monkeypatch.syspath_prepend(str(SSL / "calibre"))
    with configure_environment(config, runtime_root=tmp_path) as cfg:
        torch.manual_seed(17)
        model = torch.nn.Sequential()
        model.encoder = FeatureEncoder(torch.nn.Linear(8, 4), torch.nn.BatchNorm1d(4))
        trainer = importlib.import_module("calibre_trainer").Trainer(model=model)
        trainer.device = device
        trainer.context.device = torch.device(device)
        data = TensorDataset(torch.randn(20, 8), torch.arange(20) % 10)
        trainer.set_personalized_datasets(data, data)
        trainer.current_round = cfg.trainer.rounds + 1
        indices = torch.utils.data.SequentialSampler(data)
        trainer.train(data, indices)
        head = copy.deepcopy(trainer.local_layers.state_dict())
        for tensor in trainer.local_layers.state_dict().values():
            tensor.zero_()
        trainer.train(data, indices)
        torch.testing.assert_close(
            trainer.local_layers.state_dict(), head, rtol=0, atol=0
        )
        assert any(tensor.count_nonzero() for tensor in head.values())
        processor = importlib.import_module("calibre_processor").AddDivergenceRateProcessor(
            trainer.client_id, trainer
        )
        rate = processor.process({})["divergence_rate"]
        assert torch.isfinite(rate) and rate >= 0
        torch.testing.assert_close(rate, trainer.context.state["divergence_rate"])
        assert not list(tmp_path.rglob("*divergence_rate.pth"))


def test_calibre_personalization_uses_the_shared_settings(monkeypatch, tmp_path):
    config = TomlConfigLoader(SSL / "configs/calibre_CIFAR10_resnet18.toml").load()
    del config["trainer"]["max_concurrency"]
    # Decay early enough to see the shared schedule within five epochs.
    config["parameters"]["personalization"]["learning_rate"]["step_size"] = 2
    monkeypatch.syspath_prepend(str(SSL / "calibre"))
    steps = []

    class Recorder(TrainerCallback):
        def on_train_step_start(self, trainer, config, batch, **kwargs):
            (group,) = trainer.optimizer.param_groups
            steps.append((trainer.train_loader.batch_size, group["lr"]))
            assert group["momentum"] == 0.9 and group["weight_decay"] == 0

    with configure_environment(config, runtime_root=tmp_path) as cfg:
        model = torch.nn.Sequential()
        model.encoder = FeatureEncoder(torch.nn.Linear(8, 4), torch.nn.BatchNorm1d(4))
        trainer = importlib.import_module("calibre_trainer").Trainer(
            model=model, callbacks=[Recorder()]
        )
        data = TensorDataset(torch.randn(20, 8), torch.arange(20) % 10)
        trainer.set_personalized_datasets(data, data)
        trainer.current_round = cfg.trainer.rounds + 1
        trainer.train(data, list(range(20)))
    # One batch in each of the five epochs.
    batch_sizes, rates = zip(*steps)
    assert batch_sizes == (32,) * 5
    assert rates == pytest.approx((0.01, 0.01, 0.003, 0.003, 0.0009))


def test_ntxent_loss_stores_the_second_view_in_its_memory_bank():
    config = TomlConfigLoader(SSL / "configs/simclr_CIFAR10_resnet18.toml").load()
    config["parameters"]["loss_criterion"]["memory_bank_size"] = [8, 4]
    with configure_environment(config):
        torch.manual_seed(17)
        criterion = loss_criterion.get()
        first, second = torch.randn(2, 4, requires_grad=True), torch.randn(2, 4)
        criterion(first, second).backward()
    assert first.grad is not None and torch.count_nonzero(first.grad)
    stored = criterion.get_buffer("memory_bank.bank")
    assert stored.shape == (8, 4)
    torch.testing.assert_close(
        stored[:2], torch.nn.functional.normalize(second, dim=1)
    )


@pytest.mark.parametrize("injected", [False, True])
def test_default_ntxent_loss_shares_negatives_only_within_one_training(injected):
    from plato.trainers.composable import ComposableTrainer
    from plato.trainers.strategies import DefaultLossCriterionStrategy

    config = TomlConfigLoader(SSL / "configs/simclr_CIFAR10_resnet18.toml").load()
    config["parameters"]["loss_criterion"]["memory_bank_size"] = [8, 4]
    config["parameters"]["optimizer"]["lr"] = 0.0  # Keep both views fixed.
    with configure_environment(config):
        torch.manual_seed(17)
        model = torch.nn.Linear(4, 4)
        data = TensorDataset(torch.randn(2, 4), torch.randn(2, 4))
        first, second = model(data.tensors[0]), data.tensors[1]
        supplied = loss_criterion.get() if injected else None
        if supplied is not None:
            supplied(first, second)  # It may have been used before the trainer.
        trainer = ComposableTrainer(
            model=model, loss_strategy=DefaultLossCriterionStrategy(supplied)
        )

        torch.manual_seed(23)
        fresh = loss_criterion.get()
        expected = [fresh(first, second).item() for _ in range(2)]
        assert expected[0] != expected[1]

        # One batch per epoch. Keep the bank across epochs and reset it on reuse.
        for client_id in (1, 1, 2):
            trainer.set_client_id(client_id)
            torch.manual_seed(23)
            trainer.train_model(
                {"epochs": 2, "batch_size": 2, "run_id": "test"}, data, None
            )
            assert trainer.run_history.get_metric_values("train_loss") == expected


def test_ntxent_memory_lasts_one_training(monkeypatch, tmp_path):
    from plato.trainers.self_supervised_learning import (
        SSLLossCriterionStrategy,
        Trainer,
    )

    config = TomlConfigLoader(SSL / "configs/simclr_CIFAR10_resnet18.toml").load()
    del config["trainer"]["max_concurrency"]
    config["trainer"].update(
        batch_size=2, epochs=1, projection_out_dim=4, projection_hidden_dim=8
    )
    config["parameters"]["loss_criterion"]["memory_bank_size"] = [8, 4]
    monkeypatch.syspath_prepend(str(SSL / "simclr"))
    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(17)
        model = importlib.import_module("simclr_model").SimCLRModel(
            FeatureEncoder(torch.nn.Linear(8, 4))
        )
        initial = copy.deepcopy(model.state_dict())
        data = [([torch.randn(8), torch.randn(8)], 0) for _ in range(4)]
        trainer = Trainer(model=model)

        def train(client_id):
            trainer.set_client_id(client_id)
            model.load_state_dict(initial)
            torch.manual_seed(23)
            trainer.train(data, list(range(4)))
            loss = trainer.run_history.get_latest_metric("train_loss")
            assert isinstance(trainer.loss_strategy, SSLLossCriterionStrategy)
            criterion = trainer.loss_strategy._ssl_criterion
            assert criterion is not None
            bank = criterion.memory_bank
            return loss, bank.bank_ptr.item()

        # Replay the same two batches on a reused worker, then switch clients.
        attempts = [train(client_id) for client_id in (1, 1, 2)]
        assert attempts == [(attempts[0][0], 4)] * 3


def test_unknown_ssl_transform_is_named_in_the_error():
    config = TomlConfigLoader(SSL / "configs/simclr_CIFAR10_resnet18.toml").load()
    config["algorithm"]["data_transforms"]["train_transform"]["name"] = "SwaV"
    with configure_environment(config):
        with pytest.raises(ValueError, match="No such SSL transform: SwaV"):
            get_transforms()
