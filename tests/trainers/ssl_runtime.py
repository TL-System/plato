"""Real Lightly checks run explicitly with the smog workspace dependencies."""

import importlib
from pathlib import Path

import torch

from plato.config import TomlConfigLoader
from plato.trainers import loss_criterion
from tests.integration.utils import configure_environment

SSL = Path(__file__).resolve().parents[2] / "examples" / "ssl"


def test_moco_loss_uses_the_configured_projection_width():
    config = TomlConfigLoader(SSL / "configs/mocov2_CIFAR10_resnet18.toml").load()
    with configure_environment(config) as cfg:
        criterion = loss_criterion.get()
        query = torch.randn(2, cfg.trainer.projection_out_dim, requires_grad=True)
        loss = criterion(query, torch.randn_like(query))
        loss.backward()
        assert query.grad is not None and torch.isfinite(query.grad).all()


def test_smog_clusters_samples_in_the_memory_bank(monkeypatch):
    config = TomlConfigLoader(SSL / "configs/smog_CIFAR10_resnet18.toml").load()
    config["trainer"].update(reset_interval=2, batch_size=4, n_groups=2)
    monkeypatch.syspath_prepend(str(SSL / "smog"))
    with configure_environment(config) as cfg:
        callback = importlib.import_module("smog_trainer").SMoGCallback()
        model = importlib.import_module("smog_model").SMoG()
        dim = cfg.trainer.projection_out_dim
        features = torch.randn(8, dim)
        callback.memory_bank(features, update=True)
        model.reset_group_features(callback.memory_bank)
        assert model.smog.group_features.shape == (2, dim)


def test_registered_ssl_losses_are_available():
    for name in loss_criterion._SSL_LOSS_CRITERION_NAMES:
        assert issubclass(loss_criterion._resolve_loss_criterion(name), torch.nn.Module)
