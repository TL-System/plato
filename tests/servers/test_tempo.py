"""Tempo assigns local epochs by silo after a global round."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from plato.config import Config

TEMPO = Path(__file__).resolve().parents[2] / "examples/three_layer_fl/tempo"


@pytest.mark.parametrize(
    "epochs, distances, expected",
    [
        (5, [1, 2, 4], [10, 7, 3]),
        (2, [1, 2], [4, 1]),
        (4, [10, 100, 1000, 10000], [8, 6, 4, 2]),
        (4, [1, None, 4], [8, 4, 2]),
        (4, [None, 0, None], [4, 4, 4]),
    ],
)
def test_tempo_epoch_range_and_silo_order(
    temp_config, monkeypatch, epochs, distances, expected
):
    monkeypatch.syspath_prepend(str(TEMPO))
    temp_config.algorithm.cross_silo = True
    temp_config.algorithm.total_silos = len(distances)
    temp_config.trainer.epochs = epochs
    server = importlib.import_module("tempo_server").Server()
    server.algorithm = SimpleNamespace(extract_weights=lambda: {"w": torch.zeros(1)})
    server.total_samples = sum(d is not None for d in distances)
    first_silo = temp_config.clients.total_clients + 1
    for index in reversed(range(len(distances))):
        distance = distances[index]
        if distance is not None:
            server.updates.append(
                SimpleNamespace(
                    client_id=first_silo + index,
                    report=SimpleNamespace(num_samples=1),
                    payload={"w": torch.tensor([distance * server.total_samples])},
                )
            )
    server._update_local_epoch_list()
    assert server.local_epoch_list == expected


def test_tempo_uses_runtime_data_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = TEMPO / "tempo_MNIST_lenet5.toml"
    monkeypatch.setattr(sys, "argv", ["tempo.py", "-c", str(config)])
    assert Path(Config().params["data_path"]).resolve() == tmp_path / "runtime/data"
