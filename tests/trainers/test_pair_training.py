"""Two rounds of training on pairs without labels, with public hooks only."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch.utils.data import TensorDataset

from plato.callbacks.trainer import TrainerCallback
from plato.clients import simple
from plato.config import Config
from plato.datasources import registry
from plato.datasources.base import DataSource
from plato.servers import fedavg
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.base import TestingStrategy, TrainingStepStrategy
from plato.utils import toml_writer
from tests.integration.startup_harness import REPO, available_port
from tests.integration.utils import build_minimal_config


class Pairs(DataSource):
    """Each client has four rows of its own. The rejected item is the negative."""

    def __init__(self, client_id):
        super().__init__()
        chosen = torch.tensor([[1, 0.5], [1, 1], [1, 1.5], [1, 2]])
        if client_id == 2:
            chosen = 0.75 * chosen.flip(1)
        self.trainset = TensorDataset(torch.stack([chosen, -chosen], dim=1))
        self.testset = TensorDataset(torch.tensor([[[1.0, 1.0], [-1.0, -1.0]]]))


partitioned: dict[str, Any] = cast(Any, registry.registered_partitioned_datasources)
partitioned["pairs"] = SimpleNamespace(DataSource=Pairs)


class PairStep(TrainingStepStrategy):
    """Prefer the chosen item, and record two measures of this client."""

    def training_step(
        self, model, optimizer, examples, labels, loss_criterion, context
    ):
        assert labels is None
        chosen, rejected = examples.unbind(1)
        optimizer.zero_grad()
        gap = model(chosen) - model(rejected)
        loss = torch.nn.functional.softplus(-gap).mean()
        loss.backward()
        optimizer.step()
        context.run_history.update_metric("margin", gap.detach().mean().item())
        context.run_history.update_metric("win_rate", (gap > 0).float().mean().item())
        return loss


class WinRate(TestingStrategy):
    metric = "win_rate"

    def test_model(self, model, config, testset, sampler, context):
        chosen, rejected = testset.tensors[0].to(context.device).unbind(1)
        with torch.no_grad():
            return self.score(model(chosen) - model(rejected))

    def score(self, gap):
        return (gap > 0).float().mean().item()


class Reward(WinRate):
    metric = "reward"

    def score(self, gap):
        return -torch.nn.functional.softplus(-gap).mean().item()


def scorer():
    model = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    return model


def show(kind, **values):
    print(json.dumps({"kind": kind, **values}), flush=True)


class ShowMeasures(TrainerCallback):
    def on_train_run_end(self, trainer, config, **kwargs):
        measures = {
            name: list(trainer.run_history.get_metric_values(name))
            for name in ("margin", "win_rate")
        }
        show("client", client=trainer.client_id, **measures)


class PairServer(fedavg.Server):
    def weights_aggregated(self, updates):
        for update in updates:
            show("report", payload=list(update.payload), **vars(update.report))

    def server_will_close(self):
        algorithm = cast(Any, self.algorithm)
        show("end", weights=algorithm.extract_weights()["weight"].tolist())


class PairTrainer(ComposableTrainer):
    def __init__(self, model=None, callbacks=None):
        test = Reward() if Config().trainer.type == "reward" else WinRate()
        super().__init__(
            model, callbacks, training_step_strategy=PairStep(), testing_strategy=test
        )


def run_pairs(tmp_path, metric=None, target=None):
    config = build_minimal_config(
        rounds=2 if metric is None else 3, model_name="scorer"
    )
    config["server"].update(port=available_port(), random_seed=4, do_test=False)
    if metric:
        config["trainer"]["type"] = metric
        config["trainer"][f"target_{metric}"] = target
        config["clients"]["do_test"] = True
    config["data"].update(datasource="pairs", sampler="all_inclusive")
    config["parameters"]["optimizer"]["lr"] = 0.1
    toml_writer.dump(config, tmp_path / "pairs.toml")
    run = subprocess.run(
        [
            *(sys.executable, "-m", "tests.trainers.test_pair_training"),
            *("-c", "pairs.toml", "-b", ".", "--cpu"),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return [
        json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")
    ]


@pytest.mark.integration
@pytest.mark.parametrize(
    "metric, target, expected", [("win_rate", 1, [1]), ("reward", -0.3, [-0.37, -0.26])]
)
def test_pair_score_ends_the_run(tmp_path, metric, target, expected):
    shown = run_pairs(tmp_path, metric, target)
    reports = [line for line in shown if line["kind"] == "report"]
    assert [r["accuracy"] for r in reports] == pytest.approx(expected, abs=0.01)
    private = {"metric", "higher_is_better", "win_rate", "reward", "margin"}
    assert all(private.isdisjoint(report) for report in reports)
    assert shown[-1]["kind"] == "end"


@pytest.mark.integration
def test_two_rounds_of_training_on_pairs(tmp_path):
    shown = run_pairs(tmp_path)
    first, second = (line for line in shown if line["kind"] == "client")
    assert (first["client"], second["client"]) == (1, 2)
    assert first["margin"] == pytest.approx([0, 0.4625], abs=1e-4)
    assert second["margin"] == pytest.approx([0.5474, 1.0026], abs=1e-4)
    assert first["win_rate"] == [0, 1] and second["win_rate"] == [1, 1]

    reports = [line for line in shown if line["kind"] == "report"]
    losses = [report["train_loss"] for report in reports]
    assert losses == pytest.approx([0.59123, 0.38508], abs=1e-5)
    for report in reports:
        assert report["num_samples"] == 4 and report["payload"] == ["weight"]
        # The measures stay on the client.
        assert not {"margin", "win_rate"} & report.keys()

    (end,) = (line for line in shown if line["kind"] == "end")
    assert end["weights"][0] == pytest.approx([0.287923, 0.327253], abs=1e-6)


if __name__ == "__main__":
    PairServer(model=scorer, trainer=PairTrainer).run(
        simple.Client(
            model=scorer, trainer=PairTrainer, trainer_callbacks=[ShowMeasures]
        )
    )
