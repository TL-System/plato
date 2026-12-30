"""Tests for pFedGraph trainer strategies."""

import pytest
import torch
from torch import nn

from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.algorithms.pfedgraph_strategy import (
    PFedGraphLossStrategy,
)
from plato.trainers.strategies.base import TrainingContext


def test_pfedgraph_loss_maximizes_similarity(temp_config):
    model = nn.Linear(2, 2, bias=False)
    loss = PFedGraphLossStrategy(lambda_reg=1.0)
    trainer = ComposableTrainer(model=model, loss_strategy=loss)
    outputs = torch.zeros((1, 2))
    labels = torch.zeros(1, dtype=torch.long)
    base_loss = nn.CrossEntropyLoss()(outputs, labels)

    for client, direction in [(1, 1), (2, -1), (1, 1)]:
        trainer.set_client_id(client)
        with torch.no_grad():
            model.weight.copy_(direction * torch.eye(2))
        loss.on_train_start(trainer.context)
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))
        actual = loss.compute_loss(outputs, labels, trainer.context)
        torch.testing.assert_close(actual, base_loss - direction)


def test_pfedgraph_rejects_a_missing_or_incompatible_reference(temp_config):
    context = TrainingContext()
    context.model = nn.Linear(2, 2)
    loss = PFedGraphLossStrategy()
    loss.setup(context)
    outputs, labels = torch.zeros(1, 2), torch.zeros(1, dtype=torch.long)
    with pytest.raises(RuntimeError, match="reference"):
        loss.compute_loss(outputs, labels, context)
    loss.on_train_start(context)
    context.model.bias.requires_grad_(False)
    with pytest.raises(ValueError, match="reference"):
        loss.compute_loss(outputs, labels, context)


def test_pfedgraph_needs_no_trainable_parameters_with_zero_penalty(temp_config):
    context = TrainingContext()
    context.model = nn.Identity()
    loss = PFedGraphLossStrategy(lambda_reg=0)
    loss.setup(context)
    loss.on_train_start(context)
    outputs, labels = torch.zeros(1, 2), torch.zeros(1, dtype=torch.long)
    actual = loss.compute_loss(outputs, labels, context)
    torch.testing.assert_close(actual, nn.CrossEntropyLoss()(outputs, labels))
