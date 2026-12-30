"""Favor 2, including reference tensors from the study's CPU traces."""

import asyncio
import csv
import json
from collections import deque
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import SequentialSampler, TensorDataset

from plato.clients import simple
from plato.config import Config
from plato.models.lenet5 import Model
from plato.samplers import dirichlet
from plato.serialization.safetensor import deserialize_tree
from tests.test_utils.fakes import FakeDatasource, FakeModel, train

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/client_selection/favor2"


@pytest.fixture(autouse=True)
def example_path(monkeypatch):
    # The original Favor example also has a train_agent.py.
    monkeypatch.syspath_prepend(str(EXAMPLE.parents[1]))
    monkeypatch.syspath_prepend(str(EXAMPLE))


def test_contact_features():
    from favor2_agent import layer_features

    data = load_file(EXAMPLE / "golden/mnist.safetensors")
    actual = layer_features(data["trained_last"], data["start"], 10)
    torch.testing.assert_close(actual, data["contact"][:3])


@pytest.mark.parametrize("dataset", ["mnist", "fashion"])
def test_golden_trace(dataset):
    from favor2_agent import Agent, features, normalize_contact

    name = "mnist" if dataset == "mnist" else "fashionmnist"
    agent = Agent()
    agent.load_state_dict(load_file(EXAMPLE / f"{name}-agent.safetensors"))
    data = load_file(EXAMPLE / f"golden/{dataset}.safetensors")
    contact = normalize_contact(data["contact"][None])
    last = torch.full((1, 100), -1.0)
    counts = torch.zeros_like(last)
    for t, group in enumerate(data["groups"]):
        state = features(
            contact, data["global_last"][t : t + 1], data["start"], last, counts, t, 10
        )
        torch.testing.assert_close(state[0, :3], data["features"][t])
        encoded = agent.encode(state)
        crowd = encoded.mean(1, keepdim=True).expand_as(encoded)
        scores = agent.score(encoded, torch.zeros_like(encoded), crowd, 0, 10)
        torch.testing.assert_close(scores[0], data["first_scores"][t])
        assert torch.equal(agent.pick(state, 10)[0, 0], group)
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


@pytest.mark.parametrize("batches", [10, 3, 13])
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
    for step in range(batches):
        offset = (step * 10) % len(images)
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


def test_practice_rewards():
    from client_selection.favor2.train_agent import rewards

    data = load_file(EXAMPLE / "golden/learn.safetensors")
    torch.testing.assert_close(rewards(data["halves"].mean(-1)), data["targets"])
    # The floor is in percentage points. Only the first 50 groups set the scale.
    tied = torch.tensor([[30.0] * 50 + [30.1, 40.0, 10.0]])
    torch.testing.assert_close(
        rewards(tied)[0, -3:], torch.tensor([2.0, 4.0, -4.0]), atol=1e-5, rtol=1e-5
    )


def test_golden_learning_step():
    from client_selection.favor2.train_agent import learn_step
    from favor2_agent import Agent

    # The study initialized a fresh network with seed zero. The 16 sampled
    # states include repeats and were stored in half precision during practice.
    data = load_file(EXAMPLE / "golden/learn.safetensors")
    state = data["features"][data["index"]].float()
    groups = data["groups"].long()
    torch.manual_seed(0)
    agent = Agent()
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.001)
    torch.testing.assert_close(agent.path(state, groups), data["scores"])
    loss = learn_step(agent, optimizer, state, groups, data["rewards"])
    torch.testing.assert_close(loss, data["loss"])
    for name, weight in agent.state_dict().items():
        torch.testing.assert_close(weight, data[f"after.{name}"])


def practice_model():
    from plato.models.general_multilayer import build_mlp_from_config

    return build_mlp_from_config(
        dict(
            input_dim=4,
            hidden_layers_dim=[6],
            output_dim=3,
            batch_norms=[{}, None],
            activations=["relu", None],
            dropout_ratios=[0.0, 0.0],
        )
    )


@pytest.mark.parametrize("contact", [False, True])
def test_vectorized_sgd_matches_independent_models(contact):
    from favor2_simulator import Settings, Simulator

    images = torch.randn(60, 4, generator=torch.Generator().manual_seed(0))
    labels = torch.arange(60) % 3
    settings = Settings(
        total_clients=3,
        per_round=2,
        partition_size=8,
        batch_size=4,
        epochs=2,
        contact_batches=3,
    )
    sim = Simulator(practice_model, images, labels, settings)
    seeds = range(10000, 10002)
    start = sim.start(seeds)
    own = torch.stack([sim.split(seed) for seed in seeds])
    assert own.shape == (2, 3, 8)
    assert own.max() < 48
    assert all(row.unique().numel() == 8 for row in own.flatten(0, 1))
    trained = sim.train(start, own, torch.Generator().manual_seed(5), contact=contact)
    generator = torch.Generator().manual_seed(5)
    orders = [torch.rand(2, 3, 8, generator=generator).argsort(-1) for _ in range(2)]
    for run, seed in enumerate(seeds):
        for device in range(3):
            torch.manual_seed(seed)
            model = practice_model()
            torch.testing.assert_close(
                model.state_dict(), {key: value[run] for key, value in start.items()}
            )
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
            # Two batches per epoch. A three-batch contact needs a new shuffle.
            order = torch.cat([epoch[run, device] for epoch in orders])
            steps = settings.contact_batches if contact else 4
            for batch in own[run, device, order].split(4)[:steps]:
                optimizer.zero_grad()
                nn.functional.cross_entropy(
                    model(images[batch]), labels[batch]
                ).backward()
                optimizer.step()
            for key, value in model.state_dict().items():
                torch.testing.assert_close(trained[key][run, device], value)

    # Two averages per split. Only the last fifth of the images may score them.
    groups = torch.tensor([[[0, 1], [0, 2]], [[1, 2], [1, 0]]])
    actual = sim.accuracy(trained, groups)
    for run, choices in enumerate(groups):
        for i, pair in enumerate(choices):
            model = practice_model().eval()
            model.load_state_dict(
                {
                    key: value[run, pair].float().mean(0)
                    for key, value in trained.items()
                }
            )
            correct = model(images[48:]).argmax(-1) == labels[48:]
            assert actual[run, i].item() == pytest.approx(
                correct.float().mean().item() * 100
            )


def test_tiny_practice_and_fresh_fit_on_cpu():
    from client_selection.favor2.train_agent import fit, practice, train_agent
    from favor2_agent import Agent
    from favor2_simulator import Settings, Simulator

    settings = Settings(
        total_clients=6,
        per_round=2,
        partition_size=8,
        epochs=1,
        batch_size=4,
        contact_batches=1,
        splits_per_batch=2,
        batches=2,
        rounds=4,
        score_every=2,
        practice_steps=1,
        fit_steps=4,
    )
    images = torch.randn(60, 4, generator=torch.Generator().manual_seed(0))
    sim = Simulator(practice_model, images, torch.arange(60) % 3, settings)
    agent = Agent()
    gen = torch.Generator().manual_seed(0)
    first, later = practice(sim, agent, gen, batch=0)
    assert first.state.shape == (2, 6, 3, 19)
    assert first.groups.shape == (2, 110, 2)
    assert first.reward.shape == (2, 110)
    assert first.state.dtype == torch.float16
    assert first.state[..., 13].eq(1).all()
    torch.testing.assert_close(first.groups[:, -10:], first.groups[:, 51:61])
    assert later.groups[:, -10].tolist() == [[0, 1], [0, 1]]
    assert later.groups[:, -9:, 0].eq(0).all()
    assert later.state[:, :2, :, 12].eq(0).all()
    assert later.state[:, :2, :, 13].eq(0).all()
    assert later.groups.sort(-1).values.diff(dim=-1).gt(0).all()
    shifted, _ = practice(sim, agent, gen, batch=1)
    assert shifted.state[..., 18].float().mean().item() == pytest.approx(
        np.log(2) / 4, abs=0.0001
    )
    assert torch.isfinite(later.reward).all()
    assert torch.equal(fit(first, 4).a[0].weight, fit(first, 4).a[0].weight)
    trained = train_agent(sim)
    assert not torch.equal(trained.a[0].weight, agent.a[0].weight)
    assert all(torch.isfinite(p).all() for p in trained.parameters())


@pytest.mark.parametrize(
    "dataset, batches, rounds, every, states",
    [("MNIST", 11, 40, 4, 1100), ("FashionMNIST", 9, 60, 6, 900)],
)
def test_practice_schedule(temp_config, dataset, batches, rounds, every, states):
    from client_selection.favor2.train_agent import training_settings

    temp_config.data.update(dataset_name=dataset, concentration=0.1, partition_size=600)
    temp_config.trainer.batch_size = 10
    settings = training_settings()
    assert (settings.batches, settings.rounds, settings.score_every) == (
        batches,
        rounds,
        every,
    )
    assert settings.splits_per_batch * batches * (rounds // every) == states
    assert settings.practice_steps == 300
    assert settings.fit_steps == 4000


def test_train_and_reload_on_server_images(temp_config, monkeypatch):
    from client_selection.favor2 import train_agent
    from favor2_server import load_agent

    class TinyImages:
        def __init__(self, root, train, transform, download):
            assert train, "Practice may not open the test set"
            self.data = torch.zeros(80, 1, 28, 28)
            self.targets = torch.arange(80) % 10

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            return self.data[index], self.targets[index]

    monkeypatch.setattr("torchvision.datasets.MNIST", TinyImages)
    temp_config.data.update(dataset_name="MNIST", download=False, concentration=0.1)
    temp_config.trainer.model_name = "lenet5"
    temp_config.args.cpu = True
    temp_config.server.favor2 = {
        "agent_path": "custom.safetensors",
        "server_images": 60,
        "contact_batches": 1,
        "practice": dict(
            splits_per_batch=1,
            batches=1,
            rounds=1,
            score_every=1,
            practice_steps=1,
            fit_steps=4,
        ),
    }
    train_agent.main()
    path = Path(temp_config.params["base_path"]) / "custom.safetensors"
    with safe_open(path, framework="pt") as file:
        metadata = file.metadata()
        assert metadata["algorithm"] == "mc"
        settings = json.loads(metadata["settings"])
        assert settings["server_images"] == 60
        assert settings["fit_steps"] == 4
    torch.testing.assert_close(load_agent().state_dict(), load_file(path))


@pytest.mark.parametrize("dataset", ["MNIST", "FashionMNIST"])
def test_shipped_run_uses_seeded_lenet_and_matching_agent(tmp_path, dataset):
    from client_selection.favor2.favor2 import start_model
    from favor2_server import Server

    cfg = Config.load(EXAMPLE / f"favor2_{dataset}_lenet5.toml", base=tmp_path)
    cfg.server.do_test = False
    model = start_model()
    server = Server(model=model)
    server.configure()
    torch.manual_seed(cfg.server.random_seed)
    torch.testing.assert_close(server.server_payload(1), Model().state_dict())
    assert cfg.clients.total_clients == 100 and cfg.clients.per_round == 10
    assert cfg.data.concentration == 0.1 and cfg.data.partition_size == 600
    assert cfg.trainer.batch_size == 10 and cfg.trainer.epochs == 5
    assert cfg.parameters.optimizer.lr == 0.01
    assert cfg.parameters.optimizer.momentum == 0.5


def test_comparison_starts_from_identical_models(tmp_path, monkeypatch, capsys):
    from client_selection.favor2 import compare
    from favor2_data import DataSource

    from plato.servers import fedavg

    starts = []

    def start(server, client):
        assert client.custom_datasource is server.custom_datasource is DataSource
        server.configure()
        starts.append(server.server_payload(1))

    monkeypatch.setattr(fedavg.Server, "run", start)
    for method in ("favor2", "random", "afl", "oort"):
        cfg = Config.load(EXAMPLE / "favor2_MNIST_lenet5.toml", base=tmp_path)
        cfg.server.do_test = False
        compare.run(method)
        torch.testing.assert_close(starts[-1], starts[0])
        assert Path(cfg.params["result_path"]).name == f"MNIST_0.1_s1_{method}"
    digests = capsys.readouterr().out.strip().splitlines()
    assert len(digests) == 4 and len(set(digests)) == 1
    assert len(digests[0].split()[-1]) == 64


def test_summary_over_splits_skips_empty_csv(tmp_path, capsys):
    from client_selection.favor2.summarize import summarize

    for seed, values in [(1, [97, 94, 97, 98, 99]), (2, [94, 95, 96, 97, 98])]:
        folder = tmp_path / f"MNIST_0.1_s{seed}_favor2"
        folder.mkdir()
        with (folder / "run.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(["round", "accuracy"])
            writer.writerows((i, v / 100) for i, v in enumerate(values, 1))
        (folder / "empty.csv").write_text("round,accuracy\n")
    summarize(tmp_path)
    output = capsys.readouterr().out
    assert "96.50" in output
    assert "97%: first [1, 4]" in output
    assert "held [3, None]" in output
