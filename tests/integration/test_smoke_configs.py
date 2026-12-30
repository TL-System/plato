"""
Integration smoke tests covering minimal client-server orchestration.
"""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset

from tests.integration.utils import (
    async_run,
    build_minimal_config,
    configure_environment,
)


class MNISTSmokeDatasource:
    """Datasource returning image-shaped tensors for LeNet smoke tests."""

    def __init__(self, train_size: int = 4, test_size: int = 2):
        self._train = TensorDataset(
            torch.randn(train_size, 1, 28, 28),
            torch.randint(0, 10, (train_size,)),
        )
        self._test = TensorDataset(
            torch.randn(test_size, 1, 28, 28),
            torch.randint(0, 10, (test_size,)),
        )

    def num_train_examples(self):
        return len(self._train)

    def get_train_set(self):
        return self._train

    def get_test_set(self):
        return self._test


@pytest.mark.integration
def test_fedavg_lenet5_smoke(monkeypatch):
    """End-to-end smoke test for a minimal FedAvg run."""
    config = build_minimal_config(
        rounds=1,
        clients_per_round=1,
        model_name="lenet5",
    )
    with configure_environment(config):
        datasources_registry = import_module("plato.datasources.registry")
        processor_registry = import_module("plato.processors.registry")

        fake_datasource = MNISTSmokeDatasource()

        monkeypatch.setattr(
            datasources_registry,
            "get",
            lambda *args, **kwargs: fake_datasource,
        )
        monkeypatch.setattr(
            processor_registry,
            "get",
            lambda *args, **kwargs: (None, None),
        )

        server_mod = import_module("plato.servers.fedavg")
        server = server_mod.Server()
        server.configure()

        # Build fake updates to trigger aggregation without real clients.
        trainer = server.trainer
        assert trainer is not None
        model = trainer.model
        assert model is not None
        weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        update = SimpleNamespace(
            client_id=1,
            report=SimpleNamespace(
                num_samples=1,
                accuracy=0.5,
                processing_time=0.1,
                comm_time=0.1,
                training_time=0.1,
            ),
            payload=weights,
        )
        server.updates = [update]
        server.current_round = 0
        server.context.current_round = 0

        async_run(server._process_reports())
        assert server.accuracy >= 0


@pytest.mark.integration
def test_split_learning_smoke(tmp_path):
    """Finish a turn with in-memory gradients and a front-only reply."""
    from plato.servers.split_learning import Server

    config = build_minimal_config(trainer_type="split_learning")
    config["algorithm"]["type"] = "split_learning"
    config["parameters"]["model"] = {"cut_layer": "relu4"}
    config["server"]["do_test"] = False

    with configure_environment(config, runtime_root=tmp_path):
        server = Server()
        server.configure()

        def receive(kind, payload):
            report = SimpleNamespace(type=kind, num_samples=2)
            server.updates = [
                SimpleNamespace(client_id=1, report=report, payload=payload)
            ]
            async_run(server._aggregate_reports())

        server.current_round = 1
        receive("features", [(torch.randn(2, 84), torch.tensor([0, 1]))])
        payload, kind = server.server_payload(1)
        assert kind == "gradients"
        assert payload is server.require_trainer().cut_layer_grad
        assert payload[0].shape == (2, 84)
        server.current_round = 2
        front = server.require_algorithm().extract_front_weights()
        assert len(front) == 8 and "fc5.weight" not in front
        receive("weights", front)
        assert server.server_payload(1) == (None, "prompt")
        assert not list(tmp_path.rglob("*.pth"))
