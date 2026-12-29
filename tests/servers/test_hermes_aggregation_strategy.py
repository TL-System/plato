"""Tests for Hermes pruning and personalized aggregation."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from plato.config import Config
from plato.processors.pipeline import Processor
from plato.trainers.strategies.loss_criterion import DefaultLossCriterionStrategy


@pytest.fixture
def hermes(temp_config, monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "examples/personalized_fl/hermes"
    monkeypatch.syspath_prepend(str(directory))
    import hermes_server

    Config().server.do_test = False
    server = hermes_server.Server(model=lambda: nn.Sequential(nn.Linear(2, 2)))
    server.configure()
    return server


def test_initial_masks_follow_convolution_and_linear_module_order(hermes):
    import hermes_pruning

    model = nn.Sequential(nn.Conv2d(1, 2, 1), nn.BatchNorm2d(2), nn.Linear(2, 3))
    masks = hermes_pruning.make_init_mask(model)
    assert [mask.shape for mask in masks] == [(2, 1, 1, 1), (3, 2)]
    assert all(np.all(mask == 1) for mask in masks)


def test_first_personalized_model_is_sent_only_to_its_client(hermes):
    personalized = {"0.weight": torch.ones(2, 2)}
    hermes.update_client_model([personalized], [SimpleNamespace(client_id=1)])
    hermes.selected_client_id = 1
    assert hermes.customize_server_payload({}) is personalized
    hermes.selected_client_id = 2
    assert hermes.customize_server_payload({}) == {}


def test_hermes_shares_only_surviving_weights_and_averages_bias(hermes):
    masks = [None, [np.array([[1, 1], [0, 0]])]]
    weights = [
        {"0.weight": torch.ones(2, 2), "0.bias": torch.ones(2)},
        {
            "0.weight": torch.tensor([[5.0, 5.0], [0.0, 0.0]]),
            "0.bias": torch.full((2,), 5.0),
        },
    ]
    hermes.updates = [
        SimpleNamespace(
            client_id=index + 1,
            report=SimpleNamespace(
                num_samples=count,
                accuracy=0.0,
                processing_time=0,
                training_time=0,
                comm_time=0,
            ),
            payload=[weights[index], masks[index]],
        )
        for index, count in enumerate([3, 1])
    ]
    asyncio.run(hermes._process_reports())
    for client_id, local in [(1, 1.0), (2, 0.0)]:
        hermes.selected_client_id = client_id
        model = hermes.customize_server_payload(hermes.algorithm.extract_weights())
        torch.testing.assert_close(
            model["0.weight"], torch.tensor([[2.0, 2.0], [local, local]])
        )
        torch.testing.assert_close(model["0.bias"], torch.full((2,), 2.0))
    torch.testing.assert_close(
        hermes.algorithm.extract_weights()["0.weight"],
        torch.tensor([[2.0, 2.0], [0.75, 0.75]]),
    )


def test_hermes_masks_survive_training_and_return_plain_state_dicts(
    hermes, monkeypatch, fake_datasource_cls
):
    import hermes_trainer
    from hermes_callback import HermesCallback

    monkeypatch.setattr(
        hermes_trainer.datasources_registry,
        "get",
        lambda client_id: fake_datasource_cls(),
    )
    Config().trainer.rounds = 3
    Config().clients.pruning_amount = 0.25
    Config().clients.pruning_target = 0.5
    model = nn.Linear(2, 4, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.arange(1.0, 5.0).view(4, 1).expand(4, 2))
    trainer = hermes_trainer.Trainer(model=model)
    trainer.set_client_id(1)
    monkeypatch.setattr(trainer, "test_model", lambda *_: 1.0)
    trainer.loss_strategy = DefaultLossCriterionStrategy(lambda x, y: x.sum())
    trainer.loss_strategy.setup(trainer.context)
    callback = next(
        cb for cb in trainer.callbacks
        if isinstance(cb, hermes_trainer.HermesPruningCallback)
    )
    data = torch.utils.data.TensorDataset(torch.ones(1, 2), torch.tensor([0]))
    client = SimpleNamespace(trainer=trainer, client_id=1)
    for r, (should_prune, removed) in enumerate([(True, 1), (True, 2), (False, 2)], 1):
        trainer.current_round = r
        trainer.train_model(
            {**Config().trainer._asdict(), "epochs": 1, "run_id": "hermes"}, data, [0]
        )
        assert callback.need_prune is should_prune
        outbound = Processor([])
        HermesCallback().on_outbound_ready(client, None, outbound)
        weights, masks = outbound.process(model.state_dict())
        assert set(weights) == {"weight"}
        torch.testing.assert_close(weights["weight"][:removed], torch.zeros(removed, 2))
        expected = np.ones((4, 2))
        expected[:removed] = 0
        np.testing.assert_array_equal(masks[0], expected)
        assert callback.pruned_amount == 25 * removed
