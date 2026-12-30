"""Favor 2, including reference tensors from the study's CPU traces."""

import asyncio
import csv
from collections import deque
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import SequentialSampler, TensorDataset

from plato.clients import simple
from plato.models.lenet5 import Model
from plato.samplers import dirichlet
from plato.serialization.safetensor import deserialize_tree
from tests.test_utils.fakes import FakeDatasource, FakeModel, train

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


@pytest.mark.parametrize(
    "section, key, value, message",
    [
        ("trainer", "type", "diff_privacy", "private training"),
        ("trainer", "differential_privacy", True, "private training"),
        ("trainer", "dp_epsilon", 1.0, "private training"),
        ("trainer", "dp_max_grad_norm", 1.0, "private training"),
        ("trainer", "dp_delta", 1e-5, "private training"),
        ("clients", "dp_epsilon", 1, "private training"),
        ("server", "dp_delta", 1e-5, "private training"),
        ("server", "differential_privacy", True, "private training"),
        ("algorithm", "defense", "DP", "private training"),
        ("clients", "outbound_processors", ["model_encrypt"], "upload"),
        ("clients", "outbound_processors", ["model_quantize"], "upload"),
        ("clients", "outbound_processors", ["structured_pruning"], "upload"),
        ("server", "inbound_processors", ["custom"], "upload"),
        ("server", "type", "fedavg_he", "upload"),
        ("clients", "type", "simple_he", "upload"),
        ("clients", "encrypt_ratio", 0.2, "upload"),
        ("server", "synchronous", False, "synchronous"),
        ("server", "asynchronous", True, "synchronous"),
        ("server", "request_update", True, "synchronous"),
        ("server", "fedbuff", True, "synchronous"),
        ("algorithm", "cross_silo", True, "cross-silo"),
        ("algorithm", "total_silos", 2, "cross-silo"),
        ("server", "type", "fedavg_cross_silo", "cross-silo"),
        ("server", "disable_clients", True, "start clients"),
        ("args", "resume", True, "--resume"),
        ("clients", "per_round", 3, "clients.per_round"),
        ("server", "favor2", {"contact_batches": 0}, "contact_batches"),
    ],
)
def test_config_refused_at_start(temp_config, section, key, value, message):
    from favor2_server import Server

    settings = getattr(temp_config, section)
    setattr(settings, key, value)
    with pytest.raises(ValueError, match=message):
        Server()
    assert getattr(settings, key) == value


@pytest.fixture
def small_run(temp_config, tmp_path):
    from favor2_agent import Agent

    torch.manual_seed(12)
    path = tmp_path / "agent.safetensors"
    temp_config.server.favor2 = {"contact_batches": 1, "agent_path": str(path)}
    temp_config.data.dataset_name = "toy"
    temp_config.clients.total_clients = 5
    temp_config.trainer.rounds = 2
    metadata = {"algorithm": "mc", "dataset": "toy", "model": "toy_model"}
    save_file(Agent().state_dict(), path, metadata=metadata)
    return temp_config, path


def test_model_and_private_server_refused_at_start(small_run):
    from favor2_server import Server

    from plato.trainers.basic import Trainer

    class Private(Trainer):
        is_private = True

    with pytest.raises(ValueError, match="linear layer"):
        Server(model=nn.ReLU).configure()
    with pytest.raises(ValueError, match="private training"):
        Server(model=FakeModel, trainer=Private).configure()


@pytest.mark.parametrize("problem", ["missing", "file", "weights", "dataset", "nan"])
def test_incompatible_agent_refused_at_start(small_run, problem):
    from favor2_server import Server

    config, path = small_run
    if problem == "missing":
        path.unlink()
    elif problem == "file":
        path.write_text("not an agent")
    elif problem == "dataset":
        config.data.dataset_name = "MNIST"
    else:
        weights = load_file(path)
        if problem == "nan":
            weights["a.0.bias"][0] = torch.nan
        else:
            del weights["a.0.bias"]
        save_file(
            weights,
            path,
            metadata={"algorithm": "mc", "dataset": "toy", "model": "toy_model"},
        )
    with pytest.raises(ValueError, match="agent"):
        Server(model=FakeModel).configure()


def test_contact_then_two_rounds(small_run, monkeypatch):
    """Connect two real workers and the server through an in-memory event queue."""
    from favor2_client import ContactTraining
    from favor2_server import Server

    config, _ = small_run
    config.clients.outbound_processors = ["model_compress"]
    server = Server(model=FakeModel, datasource=FakeDatasource)
    server.configure()
    initial = server.server_payload(1)
    pending = deque()
    visits = [[], [], []]

    async def assign(event, data, room):
        assert event == "payload_to_arrive"
        pending.append((room, data["response"]))

    async def finish():
        server._closing = True

    monkeypatch.setattr(server, "_close", finish)
    server.sio = SimpleNamespace(emit=assign)

    async def run():
        workers = {}
        replies = deque()

        async def reply(event, data):
            assert event == "client_report"
            replies.append(data)

        for i in (1, 2):
            worker = simple.Client(
                model=FakeModel,
                datasource=FakeDatasource,
                training_strategy=ContactTraining(),
            )
            worker.sio = SimpleNamespace(sid=str(i), emit=reply)
            workers[str(i)] = worker
            await server.register_client(str(i), i)

        while pending:
            sid, response = pending.popleft()
            rnd = response["current_round"]
            visits[rnd].append(response["id"])
            if rnd <= 1:
                torch.testing.assert_close(server.server_payload(1), initial)

            worker = workers[sid]
            await worker._require_composable().on_payload_to_arrive(response)
            data = replies.popleft()
            await server._client_report_arrived(sid, data["id"], data["report"])

    asyncio.run(run())
    assert visits[0] == list(range(1, 6))
    assert all(len(set(ids)) == len(ids) == 2 for ids in visits[1:])
    assert server.current_round == 2 and server._closing
    assert server.client_selection_strategy.counts.sum() == 4
    assert not torch.equal(
        initial["linear.weight"], server.server_payload(1)["linear.weight"]
    )
    (results,) = Path(config.params["result_path"]).glob("*.csv")
    with results.open() as file:
        assert [row["round"] for row in csv.DictReader(file)] == ["1", "2"]


def test_every_partition_excludes_server_images(temp_config, monkeypatch):
    from favor2_data import DataSource

    class NumberedImages:
        classes = list(range(10))

        def __init__(self, root, train, transform, download):
            self.data = torch.arange(60_000 if train else 10_000)
            self.targets = self.data % 10

        def __len__(self):
            return len(self.data)

    monkeypatch.setattr("torchvision.datasets.MNIST", NumberedImages)
    temp_config.clients.total_clients = 100
    temp_config.data.update(
        dataset_name="MNIST", download=False, concentration=0.1, partition_size=600
    )
    permutation = np.random.default_rng(0).permutation(60_000)
    source = DataSource()
    images = source.get_train_set().data
    held = DataSource(server=True).get_train_set().data
    np.testing.assert_array_equal(held, permutation[:10_000])
    np.testing.assert_array_equal(images, permutation[10_000:])
    np.testing.assert_array_equal(source.targets(), images % 10)
    np.testing.assert_array_equal(source.get_test_set().data, np.arange(10_000))
    forbidden = set(held.tolist())
    for client_id in range(1, 101):
        sampled = list(dirichlet.Sampler(source, client_id, testing=False).get())
        assert len(set(sampled)) == len(sampled) == 600
        assert forbidden.isdisjoint(images[sampled].tolist())

    temp_config.server.favor2 = {"server_images": 500}
    np.testing.assert_array_equal(DataSource().get_train_set().data, permutation[500:])
    temp_config.server.favor2["server_images"] = 60_000
    with pytest.raises(ValueError, match="server_images"):
        DataSource()
