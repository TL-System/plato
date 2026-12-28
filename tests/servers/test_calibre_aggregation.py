"""Calibre averages client updates by their samples and divergence."""

import asyncio
import importlib
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from plato.trainers.composable import ComposableTrainer

CALIBRE = Path(__file__).resolve().parents[2] / "examples/ssl/calibre"


@pytest.mark.parametrize(
    "samples,divergences,shares",
    [
        ((20, 20), (2.0, 2.0), (1 / 2, 1 / 2)),
        # Weights 10 / 2 and 30 / 1.
        ((10, 30), (2.0, 1.0), (1 / 7, 6 / 7)),
        ((5,), (4.0,), (1.0,)),
    ],
)
def test_model_moves_by_the_weighted_average_of_the_updates(
    temp_config, monkeypatch, samples, divergences, shares
):
    monkeypatch.syspath_prepend(str(CALIBRE))
    server = importlib.import_module("calibre_server").Server(
        model=lambda: torch.nn.BatchNorm1d(2), trainer=ComposableTrainer
    )
    server.init_trainer()
    before = server.algorithm.extract_weights()
    moves = [14, 7][: len(samples)]
    server.updates = []
    for client, (count, divergence, move) in enumerate(
        zip(samples, divergences, moves, strict=True), start=1
    ):
        payload = OrderedDict((name, value + move) for name, value in before.items())
        payload["divergence_rate"] = torch.tensor(divergence)
        report = SimpleNamespace(num_samples=count)
        server.updates.append(
            SimpleNamespace(client_id=client, report=report, payload=payload)
        )

    asyncio.run(server._aggregate_reports())

    # Includes the integer counter of batches in the normalization layer.
    step = sum(share * move for share, move in zip(shares, moves, strict=True))
    for name, value in server.algorithm.extract_weights().items():
        expected = before[name] + step
        if not value.is_floating_point():
            expected = expected.round()
        assert value.dtype == before[name].dtype
        torch.testing.assert_close(value, expected.to(value.dtype))
    assert server.total_samples == sum(samples)
