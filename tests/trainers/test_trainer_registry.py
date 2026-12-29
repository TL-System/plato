"""Trainer and optimizer selection."""

import tomllib
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from plato.config import Config
from plato.models import lenet5
from plato.trainers import optimizers, registry


def test_unknown_trainer_fails(temp_config):
    Config().trainer = Config().trainer._replace(type="missing")
    with pytest.raises(ValueError, match="No such trainer: missing"):
        registry.get(model=nn.Linear(2, 1))


def test_adam_unlearning_recipe_trains_and_unknown_optimizer_fails():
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
    with pytest.raises(ValueError, match="No such optimizer: missing"):
        optimizers.get(model, optimizer_name="missing", optimizer_params={})
