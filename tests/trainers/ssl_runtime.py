"""Real Lightly checks run explicitly with the Calibre workspace dependencies."""

import importlib
from pathlib import Path

import torch

from plato.config import TomlConfigLoader
from plato.trainers import loss_criterion
from tests.integration.utils import configure_environment

SSL = Path(__file__).resolve().parents[2] / "examples" / "ssl"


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
