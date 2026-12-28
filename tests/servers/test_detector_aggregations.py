"""The detector's robust aggregations with half-precision client models."""

import asyncio
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.integration.utils import build_minimal_config, configure_environment

DETECTOR = Path(__file__).resolve().parents[2] / "examples/detector"


@pytest.fixture
def aggregate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DETECTOR))
    config = build_minimal_config()
    config["clients"].update(total_clients=100, per_round=100, attacker_ids="1,2")

    def run(name, weights):
        root = tmp_path / str(weights[0]["weight"].dtype)
        root.mkdir()
        updates = [SimpleNamespace(client_id=i) for i in range(1, 101)]
        module = importlib.import_module("aggregations")
        strategy = getattr(module, f"{name}AggregationStrategy")()
        context = SimpleNamespace(current_round=1)
        with configure_environment(config, runtime_root=root) as current:
            current.params["session_id"] = "run"
            return asyncio.run(
                strategy.aggregate_weights(updates, {}, weights, context)
            )

    return run


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "name", ["Median", "Bulyan", "Krum", "MultiKrum", "TrimmedMean", "Afa", "FLTrust"]
)
def test_half_precision_models_aggregate_as_in_float32(aggregate, name, dtype):
    generator = torch.Generator().manual_seed(7)
    # Batch normalization counts batches, and clients have different numbers of them.
    half = [
        {
            "weight": (1 + 0.1 * torch.randn(64, generator=generator)).to(dtype),
            "batches": torch.tensor(5000 + client % 7),
        }
        for client in range(100)
    ]
    full = [{**model, "weight": model["weight"].float()} for model in half]
    half, full = aggregate(name, half), aggregate(name, full)
    assert torch.equal(half["weight"], full["weight"])
    assert torch.equal(half["batches"], full["batches"])
