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


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("side", ["server", "client"])
def test_afl_refuses_private_training_at_configuration(
    temp_config, monkeypatch, custom, side
):
    pytest.importorskip("opacus", reason="The base environment omits private training")
    from plato.trainers import diff_privacy

    example = Path(__file__).resolve().parents[2] / "examples/client_selection/afl"
    monkeypatch.syspath_prepend(str(example))
    temp_config.server.do_test = False
    if not custom:
        temp_config.trainer.type = "diff_privacy"
    trainer = diff_privacy.Trainer if custom else None
    model = torch.nn.Linear(1, 2)
    if side == "server":
        participant = importlib.import_module("afl_server").Server(
            model=model, trainer=trainer
        )
    else:
        participant = simple.Client(
            model=model,
            trainer=trainer,
            trainer_callbacks=[
                importlib.import_module("afl_callbacks").AFLPreTrainingLossCallback
            ],
            reporting_strategy=importlib.import_module(
                "afl_client"
            ).AFLReportingStrategy(),
        )
    with pytest.raises(ValueError, match="AFL.*private"):
        participant.configure()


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
