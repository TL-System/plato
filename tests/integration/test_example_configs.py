"""Exercise shipped example settings through the server and model registry."""

from pathlib import Path

import pytest
import torch

from plato.config import TomlConfigLoader
from plato.models import registry
from tests.integration.utils import configure_environment

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("path", "detector"),
    [
        ("examples/detector/asyncfilter_cifar_2.toml", "AsyncFilter"),
        ("examples/detector/asyncfilter_cinic_2.toml", "AsyncFilter"),
        ("configs/EMNIST/fedavg_async_lenet5.toml", None),
    ],
)
def test_async_server_settings(path, detector, fake_model_cls, fake_datasource_cls):
    with configure_environment(TomlConfigLoader(ROOT / path).load()) as config:
        from plato.servers import fedavg

        server = fedavg.Server(model=fake_model_cls, datasource=fake_datasource_cls)
        server.configure()
        assert server.asynchronous_mode
        assert getattr(config.server, "detector_type", None) == detector


def test_cifar100_classifier():
    path = ROOT / "configs/CIFAR100/fedavg_resnet18.toml"
    with configure_environment(TomlConfigLoader(path).load()), torch.no_grad():
        logits = registry.get().eval()(torch.zeros(1, 3, 32, 32))
        assert logits.shape == (1, 100)
