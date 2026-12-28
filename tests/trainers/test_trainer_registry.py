"""Trainer and optimizer selection for current and retired configurations."""

import tomllib
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from plato.config import Config
from plato.models import lenet5
from plato.trainers import optimizers, registry


@pytest.mark.parametrize("trainer_type", ["nanochat", "lerobot"])
def test_retired_trainer_selection_fails_with_archive_guidance(
    temp_config, trainer_type
):
    Config().trainer = Config().trainer._replace(type=trainer_type)
    with pytest.raises(ValueError, match="retired.*examples/archived/#"):
        registry.get(model=nn.Linear(2, 1))


def test_adam_unlearning_recipe_trains_and_retired_optimizer_fails():
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/unlearning/fedunlearning/fedunlearning_MNIST_lenet5.toml"
    )
    config = tomllib.loads(path.read_text())
    assert config["trainer"]["optimizer"] == "Adam"
    assert "create_graph" not in config["trainer"]
    assert "hessian_power" not in config["parameters"]["optimizer"]
    torch.manual_seed(7)
    model = lenet5.Model()
    optimizer = optimizers.get(
        model,
        optimizer_name=config["trainer"]["optimizer"],
        optimizer_params=config["parameters"]["optimizer"],
    )
    before = next(model.parameters()).detach().clone()
    loss = F.nll_loss(model(torch.randn(2, 1, 28, 28)), torch.tensor([0, 1]))
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, next(model.parameters()))
    with pytest.raises(ValueError, match="retired.*examples/archived/#adahessian"):
        optimizers.get(model, optimizer_name="AdaHessian", optimizer_params={})
