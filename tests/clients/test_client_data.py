"""One process plays several clients. Each trains on its own rows and counts them."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch.utils.data import SequentialSampler, SubsetRandomSampler, TensorDataset

from plato import client as client_launcher
from plato.algorithms.fedavg import Algorithm
from plato.callbacks.trainer import TrainerCallback
from plato.clients import self_supervised_learning as ssl
from plato.clients import simple
from plato.config import Config
from plato.datasources import base, registry
from plato.trainers.composable import ComposableTrainer
from tests.integration.utils import build_minimal_config, configure_environment
from tests.test_utils.fakes import train

ROWS = {0: 5, 1: 2, 2: 4}


class PrivateRows(base.DataSource):
    """Like FEMNIST: a file for each client, and the test set for client 0."""

    opened: list[int] = []

    def __init__(self, client_id=0, **kwargs):
        super().__init__()
        self.opened.append(client_id)
        rows = TensorDataset(
            torch.full((ROWS[client_id], 2), float(client_id)),
            torch.arange(ROWS[client_id]) % 2,
        )
        self.trainset, self.testset = rows, rows


class SharedRows(PrivateRows):
    def __init__(self, **kwargs):
        super().__init__(0)


@pytest.fixture
def sources(monkeypatch):
    """Register both sources, and return the clients whose data was opened."""
    monkeypatch.setattr(PrivateRows, "opened", [])
    partitioned = cast(Any, registry.registered_partitioned_datasources)
    monkeypatch.setitem(partitioned, "private", SimpleNamespace(DataSource=PrivateRows))
    shared = cast(Any, registry.registered_datasources)
    monkeypatch.setitem(shared, "shared", SimpleNamespace(DataSource=SharedRows))
    return PrivateRows.opened


def config_for(datasource, **data):
    config = build_minimal_config()
    config["data"].update(datasource=datasource, sampler="all_inclusive", **data)
    config["clients"]["do_test"] = True
    return config


def play(client, client_id):
    """Assign the process to a client, as a message of the server does."""
    client.client_id, client.current_round = client_id, 1
    if configure := client.state.pop("initial_configure", None):
        configure()
    client.share_identity()
    client._composable._load_data_and_model()


class SeeRows(TrainerCallback):
    """Record whose rows the trainer has when a run starts, and in each step."""

    seen: list = []

    def on_train_run_start(self, trainer, config, **kwargs):
        self.seen.append((trainer.client_id, trainer.train_loader))

    def on_train_step_start(self, trainer, config, batch, **kwargs):
        rows = trainer.train_loader.dataset.tensors[0]
        self.seen.append((trainer.client_id, sorted(set(rows[:, 0].tolist()))))


def test_a_process_trains_each_client_on_its_own_file(sources, tmp_path, monkeypatch):
    monkeypatch.setattr(SeeRows, "seen", [])
    with configure_environment(config_for("private"), runtime_root=tmp_path):
        client = simple.Client(
            model=lambda: torch.nn.Linear(2, 2),
            trainer=ComposableTrainer,
            trainer_callbacks=[SeeRows],
        )
        client_launcher._prepare_client(client)
        reported = []
        for client_id in (1, 2, 2, 1):
            play(client, client_id)
            report, _ = asyncio.run(train(client))
            reported.append((client_id, report.num_samples))
            assert client.testset is client.datasource.get_test_set()
            assert len(client.testset) == ROWS[client_id]
    assert reported == [(1, 2), (2, 4), (2, 4), (1, 2)]
    # The second round of client 2 found its file still open.
    assert [client_id for client_id in sources if client_id] == [1, 2, 1]
    for client_id, rows in SeeRows.seen:
        assert rows is None or rows == [client_id]


def test_a_shared_source_stays_open(sources, tmp_path):
    with configure_environment(config_for("shared"), runtime_root=tmp_path):
        client = simple.Client(model=lambda: torch.nn.Linear(2, 2))
        client_launcher._prepare_client(client)
        for client_id in (1, 2, 1):
            play(client, client_id)
        assert sources == [0]
        Config().data.reload_data = True
        play(client, 1)
        assert sources == [0, 0]


def test_nothing_of_the_client_before_stays_if_its_file_is_missing(sources, tmp_path):
    with configure_environment(config_for("private"), runtime_root=tmp_path):
        client = simple.Client(model=lambda: torch.nn.Linear(2, 2))
        client_launcher._prepare_client(client)
        play(client, 1)
        with pytest.raises(KeyError):
            play(client, 3)
        data = ("datasource", "trainset", "testset", "sampler", "testset_sampler")
        assert [getattr(client, name) for name in data] == [None] * 5


def test_the_personalization_data_follow_the_client(sources, tmp_path):
    class Trainer(ComposableTrainer):
        def set_personalized_datasets(self, trainset, testset):
            self.personal = trainset

    with configure_environment(config_for("private"), runtime_root=tmp_path):
        client = ssl.Client(
            model=lambda: torch.nn.Linear(2, 2),
            datasource=SharedRows,
            trainer=Trainer,
        )
        client_launcher._prepare_client(client)
        for client_id in (1, 2, 1):
            play(client, client_id)
            personal = client.trainer.personal.tensors[0]
            assert set(personal[:, 0].tolist()) == {client_id}


class Padded:
    """Eight rows for six records, as the iid sampler pads the last clients."""

    subset_indices = [3, 1, 4, 5, 9, 2, 3, 1]

    def num_samples(self):
        return len(self.subset_indices)

    def get(self):
        return SubsetRandomSampler(self.subset_indices)


def private_client(sampler):
    """Return a client ready for private training on ten records."""
    from plato.trainers.diff_privacy import Trainer

    torch.manual_seed(5)
    client = simple.Client()
    client.client_id = client.current_round = 1
    client.trainset = TensorDataset(torch.randn(10, 2), torch.arange(10) % 2)
    client.sampler = sampler
    client.trainer = Trainer(model=torch.nn.Linear(2, 2))
    client.trainer.set_client_id(1)
    client.trainer.current_round = 1
    client.algorithm = Algorithm(client.trainer)
    return client


@pytest.fixture(params=[False, True], ids=["in-process", "worker"])
def private_config(request, tmp_path):
    pytest.importorskip("opacus", reason="The base environment omits Opacus")
    config = build_minimal_config(trainer_type="diff_privacy")
    config["trainer"].update(batch_size=3, dp_epsilon=5.0, dp_delta=1e-5)
    if request.param:
        config["trainer"]["max_concurrency"] = 1
    with configure_environment(config, runtime_root=tmp_path):
        Config().params["session_id"] = "run"
        yield config


def spent():
    """Return the entries of the accountant: noise, sample rate and steps."""
    files = Path(Config().params["model_path"]).rglob("*_accountant.json")
    return [entry for file in files for entry in json.loads(file.read_text())["history"]]


def test_private_client_reports_the_rows_it_trains_on(private_config):
    client = private_client(Padded())
    report, _ = asyncio.run(train(client))
    assert report.num_samples == 6
    # The rate, the steps and the noise come from the six records, not from eight.
    ((noise, rate, steps),) = spent()
    assert (rate, steps) == (0.5, 2)

    from opacus.accountants.utils import get_noise_multiplier

    assert noise == get_noise_multiplier(
        target_epsilon=5.0, target_delta=1e-5, sample_rate=0.5, epochs=1
    )


def test_private_client_without_rows_does_not_train(private_config):
    client = private_client([])
    before = {k: v.clone() for k, v in client.trainer.model.state_dict().items()}
    report, payload = asyncio.run(train(client))
    assert report.num_samples == 0
    assert spent() == []
    for name, value in before.items():
        torch.testing.assert_close(payload[name], value)


def test_an_empty_round_leaves_every_account_alone(private_config):
    """One trainer plays both clients, so it can hold the account of another one."""
    Config().trainer.rounds = 4
    client = private_client([0, 1, 2, 3, 4, 5])

    def play_round(client_id, current_round, rows):
        client.client_id, client.current_round, client.sampler = (
            client_id, current_round, rows,
        )
        client.share_identity()
        asyncio.run(train(client))
        files = Path(Config().params["model_path"]).rglob("*_accountant.json")
        return {file.name: file.read_bytes() for file in files}

    first = play_round(1, 1, client.sampler)
    assert len(first) == 1
    assert sum(entry[2] for entry in spent()) == 2
    kept = play_round(2, 2, [])
    assert {name: kept[name] for name in first} == first and sum(entry[2] for entry in spent()) == 2
    kept = play_round(1, 3, [])
    assert {name: kept[name] for name in first} == first and sum(entry[2] for entry in spent()) == 2
    play_round(1, 4, [0, 1, 2, 3, 4, 5])
    assert sum(entry[2] for entry in spent()) == 4


def test_a_client_counts_a_pytorch_sampler(temp_config):
    client = simple.Client()
    client.client_id = client.current_round = 1
    client.trainset = TensorDataset(torch.randn(10, 2), torch.arange(10) % 2)
    client.sampler = SequentialSampler(range(3))
    client.trainer = ComposableTrainer(model=torch.nn.Linear(2, 2))
    client.trainer.set_client_id(1)
    client.algorithm = Algorithm(client.trainer)
    report, _ = asyncio.run(train(client))
    assert report.num_samples == 3
