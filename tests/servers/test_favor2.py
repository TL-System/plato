"""Favor 2, including reference tensors from the study's CPU traces."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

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
