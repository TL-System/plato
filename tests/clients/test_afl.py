"""AFL values the global model on the client's examples before any updates."""

import asyncio
import importlib
import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import SequentialSampler, TensorDataset

from plato.clients import simple
from tests.integration.utils import build_minimal_config, configure_environment
from tests.test_utils.fakes import train


@pytest.mark.parametrize("spawn", [False, True])
def test_afl_values_uneven_batches_before_training(tmp_path, monkeypatch, spawn):
    example = Path(__file__).resolve().parents[2] / "examples/client_selection/afl"
    monkeypatch.syspath_prepend(str(example))
    config = build_minimal_config()
    config["trainer"].update(epochs=3, batch_size=2)
    if spawn:
        config["trainer"]["max_concurrency"] = 1

    with configure_environment(config, runtime_root=tmp_path) as env:
        env.args.id = 1
        torch.manual_seed(1)
        model = torch.nn.Linear(1, 2)
        inputs = torch.tensor([[1.0], [2.0], [4.0]])
        labels = torch.tensor([0, 0, 1])
        loss = torch.nn.functional.cross_entropy(model(inputs), labels, reduction="sum")
        expected = loss.item()

        client = simple.Client(
            model=model,
            trainer_callbacks=[
                importlib.import_module("afl_callbacks").AFLPreTrainingLossCallback
            ],
            reporting_strategy=importlib.import_module(
                "afl_client"
            ).AFLReportingStrategy(),
        )
        client.configure()
        client.trainset = TensorDataset(inputs, labels)
        client.sampler = SequentialSampler(client.trainset)
        report, _ = asyncio.run(train(client))

        assert report.num_samples == len(labels)
        assert report.train_loss != pytest.approx(expected / len(labels))
        assert report.valuation == pytest.approx(expected / math.sqrt(len(labels)))
        history = client.trainer.run_history
        assert history.get_metric_values("pre_train_loss") == pytest.approx([expected])
