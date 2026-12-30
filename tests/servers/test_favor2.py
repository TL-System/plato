"""Favor 2, including reference tensors from the study's CPU traces."""

import asyncio
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch import nn
from torch.utils.data import SequentialSampler, TensorDataset

from plato.clients import simple
from plato.models.lenet5 import Model
from plato.serialization.safetensor import deserialize_tree
from tests.test_utils.fakes import train

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/client_selection/favor2"


@pytest.fixture(autouse=True)
def example_path(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))


def test_contact_features():
    from favor2_agent import layer_features

    data = load_file(EXAMPLE / "golden/mnist.safetensors")
    actual = layer_features(data["trained_last"], data["start"], 10)
    torch.testing.assert_close(actual, data["contact"][:3])


@pytest.mark.parametrize("dataset", ["mnist", "fashion"])
def test_golden_trace(dataset):
    from favor2_agent import features, normalize_contact

    data = load_file(EXAMPLE / f"golden/{dataset}.safetensors")
    contact = normalize_contact(data["contact"][None])
    last = torch.full((1, 100), -1.0)
    counts = torch.zeros_like(last)
    for t, group in enumerate(data["groups"]):
        state = features(
            contact, data["global_last"][t : t + 1], data["start"], last, counts, t, 10
        )
        torch.testing.assert_close(state[0, :3], data["features"][t])
        last[0, group] = t + 1
        counts[0, group] += 1


@pytest.mark.parametrize("devices, classes, k", [(1, 1, 1), (7, 3, 7), (17, 4, 5)])
def test_greedy_group(devices, classes, k):
    from favor2_agent import Agent, features, normalize_contact

    torch.manual_seed(8)
    agent = Agent()
    contact = normalize_contact(torch.randn(2, devices, classes, 12))
    start = torch.randn(2, classes * 7)
    last = torch.full((2, devices), -1.0)
    x = features(contact, start, start, last, torch.zeros_like(last), 0, k)
    assert torch.isfinite(x).all()
    assert x.shape == (2, devices, classes, 19)
    rng = torch.random.get_rng_state()
    group = agent.pick(x, k)
    assert group.shape == (2, 1, k)
    assert all(len(row.unique()) == k for row in group)
    assert torch.equal(group, agent.pick(x.flip(2), k))
    assert torch.equal(rng, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="group size"):
        agent.pick(x, devices + 1)


@pytest.mark.parametrize("batches", [10, 3])
def test_first_contact_sends_only_the_last_layer_change(temp_config, batches):
    from favor2_client import ContactTraining

    torch.manual_seed(1)
    temp_config.trainer.batch_size = 10
    temp_config.trainer.epochs = 5
    temp_config.parameters.optimizer.update(lr=0.01, momentum=0.5)
    if batches != 10:
        temp_config.server.favor2 = {"contact_batches": batches}
    client = simple.Client(model=Model, training_strategy=ContactTraining())
    client.configure()
    images = torch.randn(120, 1, 28, 28)
    labels = torch.arange(120) % 10
    client.trainset = TensorDataset(images, labels)
    client.sampler = SequentialSampler(client.trainset)

    # Compare to independent SGD on just the first batches, including momentum.
    reference = deepcopy(client.trainer.model)
    initial = nn.utils.parameters_to_vector(reference.fc5.parameters()).detach()
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.01, momentum=0.5)
    for offset in range(0, 10 * batches, 10):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(
            reference(images[offset : offset + 10]), labels[offset : offset + 10]
        )
        loss.backward()
        optimizer.step()
    expected = nn.utils.parameters_to_vector(reference.fc5.parameters()) - initial

    report, payload = asyncio.run(train(client))
    assert set(vars(report)) == {"client_id", "training_time"}
    assert isinstance(payload, torch.Tensor)
    assert payload.shape == (850,)
    assert payload.nbytes == payload.untyped_storage().nbytes() == 3400
    received = deserialize_tree(client.outbound_processor.process(payload))
    torch.testing.assert_close(received, expected)
    assert temp_config.trainer.epochs == 5
    assert "local_steps_per_round" not in temp_config.trainer


def test_layer_by_position_or_name():
    from favor2_client import linear_layer

    model = nn.Sequential(nn.Linear(5, 3), nn.ReLU(), nn.Linear(3, 2, bias=False))
    assert linear_layer(model) is model[2]
    assert linear_layer(model, "0") is model[0]
    with pytest.raises(ValueError, match="linear layer"):
        linear_layer(model, "1")


def test_private_client_refuses_before_contact(temp_config):
    from favor2_client import ContactTraining

    client = simple.Client(model=Model, training_strategy=ContactTraining())
    client.configure()
    client.trainer.is_private = True
    with pytest.raises(ValueError, match="private training"):
        asyncio.run(train(client))
