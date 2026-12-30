"""Hierarchical Gradient Blending: weights, local data, and one round of training."""

import asyncio
import copy
import importlib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset

from plato.clients import simple
from plato.clients.strategies.defaults import DefaultTrainingStrategy
from plato.servers.strategies.base import ServerContext
from tests.integration.utils import build_minimal_config, configure_environment

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/multimodal/hgb"
EQUAL = {"accelerometer": 1 / 3, "gyroscope": 1 / 3, "fusion": 1 / 3}


class SmallData:
    """Random windows in place of the download."""

    def __init__(self):
        generator = torch.Generator().manual_seed(1)
        self.labels = torch.arange(120) % 6
        inputs = torch.randn(120, 2, 3, 128, generator=generator)
        # Both sensors know the class, so that training helps on new samples.
        inputs[..., :6] += 6 * torch.eye(6)[self.labels][:, None, None]
        self.trainset = TensorDataset(inputs, self.labels)

    def get_train_set(self):
        return self.trainset

    def num_train_examples(self):
        return len(self.trainset)

    def targets(self):
        return self.labels.numpy()

    def classes(self):
        return list("abcdef")


@pytest.fixture
def example(monkeypatch):
    """Import the modules of the example by name."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return lambda name: importlib.import_module(f"hgb_{name}")


@pytest.fixture
def config(tmp_path):
    """Return the settings of a small run, which a test may still change."""
    settings = build_minimal_config(total_clients=8)
    settings["data"].update(sampler="noniid", concentration=0.5, partition_size=50)
    settings["trainer"].update(batch_size=8)
    settings["parameters"] = {
        "optimizer": {"lr": 0.02, "momentum": 0.9, "weight_decay": 0.01}
    }

    def enter():
        return configure_environment(settings, runtime_root=tmp_path)

    return SimpleNamespace(settings=settings, enter=enter)


def new_client(example):
    """Build a client from the parts that hgb.py uses, with the same first model."""
    torch.manual_seed(1)
    client = simple.Client(
        model=example("model").Model(),
        datasource=SmallData,
        trainer=example("trainer").Trainer,
        lifecycle_strategy=example("client").HGBLifecycleStrategy(),
        training_strategy=example("client").HGBTrainingStrategy(),
    )
    client.configure()
    return client


def assign(client, client_id, z, current_round=1):
    """Prepare a client as the arrival of a server response does."""
    client.client_id, client.current_round = client_id, current_round
    lifecycle = client.lifecycle_strategy
    lifecycle.process_server_response(client, {"z": z})
    lifecycle.load_data(client)
    lifecycle.configure(client)
    lifecycle.allocate_data(client)
    return client


def play(client, weights, client_id, z=EQUAL, current_round=1):
    """Train one client for one round and return its report and weights."""
    context = assign(client, client_id, z, current_round)
    client.training_strategy.load_payload(context, copy.deepcopy(weights))
    return asyncio.run(client.training_strategy.train(context))


def test_equation_13(example):
    # a: 0.2 / (2 * 0.1^2) = 10, b: 0.1 / (2 * 0.2^2) = 1.25, sum 11.25.
    # The sign of delta O has no effect.
    weights = example("blending").blend({"a": 0.2, "b": 0.1}, {"a": 0.1, "b": -0.2})
    assert weights == pytest.approx({"a": 10 / 11.25, "b": 1.25 / 11.25})


def test_equation_15(example):
    # The second client has no gyroscope. Sums: 1.1, 0.3 and 0.6, together 2.
    reported = [
        {"accelerometer": 0.5, "gyroscope": 0.3, "fusion": 0.2},
        {"accelerometer": 0.6, "fusion": 0.4},
    ]
    assert example("blending").vote(reported, EQUAL) == pytest.approx(
        {"accelerometer": 0.55, "gyroscope": 0.15, "fusion": 0.3}
    )


def test_rule_for_undefined_weights(example):
    blend = example("blending").blend
    nan, inf = float("nan"), float("inf")
    # No gain in generalization gives no weight.
    assert blend({"a": -0.2, "b": 0.1}, {"a": 0.1, "b": 0.1}) == {"a": 0, "b": 1}
    # No change of overfitting: 0.1 / (2 * 1e-6) = 50000 against 0.2 / 2 = 0.1.
    weights = blend({"a": 0.1, "b": 0.2}, {"a": 0.0, "b": 1.0})
    assert weights == pytest.approx({"a": 50000 / 50000.1, "b": 0.1 / 50000.1})
    assert blend({"a": -0.2, "b": 0.0}, {"a": 0.1, "b": 0.1}) is None
    assert blend({"a": 0.2, "b": nan}, {"a": 0.1, "b": 0.1}) is None
    assert blend({"a": 0.2, "b": 0.1}, {"a": nan, "b": 0.1}) is None
    assert blend({"a": 0.2, "b": -inf}, {"a": 0.1, "b": nan}) is None
    assert blend({"a": 0.2, "b": inf}, {"a": 0.1, "b": 0.1}) is None


@pytest.mark.parametrize(
    "validation_after, enabled, z",
    [
        # Before training, all training losses are 0.9 and all validation losses 1.1.
        # Changes on validation data: 0.2, 0.1, -0.1. Overfitting: 0.2, 0.3, 0.6.
        # 0.2 / (2 * 0.2^2) = 2.5, 0.1 / (2 * 0.3^2) = 5 / 9, 0. Ratio 9 : 2 : 0.
        ((0.9, 1.0, 1.2), True, (9 / 11, 2 / 11, 0)),
        # Nothing generalizes better, so the client keeps what it received.
        ((1.2, 1.3, 1.4), True, (0.5, 0.3, 0.2)),
        ((0.9, 1.0, 1.2), False, (0.5, 0.3, 0.2)),
    ],
)
def test_client_report(example, config, monkeypatch, validation_after, enabled, z):
    names = list(EQUAL)
    training_after = (0.5, 0.5, 0.4)
    measured = [
        [dict.fromkeys(names, 0.9), dict.fromkeys(names, 1.1)],
        [
            dict(zip(names, training_after)),
            dict(zip(names, validation_after)),
        ],
    ]
    parts = []

    def losses(context, indices):
        parts.append(indices)
        return measured.pop(0)

    strategy = example("client").HGBTrainingStrategy
    monkeypatch.setattr(strategy, "_losses", staticmethod(losses))

    async def train(self, context):
        return SimpleNamespace(training_time=0), None

    monkeypatch.setattr(DefaultTrainingStrategy, "train", train)
    config.settings["algorithm"]["blend_modalities"] = enabled
    with config.enter():
        client = new_client(example)
        context = assign(client, 1, dict(zip(names, (0.5, 0.3, 0.2))))
        report, _ = asyncio.run(client.training_strategy.train(context))

    # 40% of 40 training and 10 validation samples, the same before and after.
    (training, validation), again = parts
    assert [training, validation] == again
    assert len(training) == 16 and set(training) < set(context.sampler.indices)
    assert len(validation) == 4 and set(validation) < set(context.state["validation"])

    assert report.training_time == 0
    assert report.z == pytest.approx(dict(zip(names, z)))
    # Line 21: both losses are blended with the new z before they are compared.
    training = sum(w * loss for w, loss in zip(z, training_after))
    validation = sum(w * loss for w, loss in zip(z, validation_after))
    assert report.delta_g == pytest.approx(1.1 - validation)
    assert report.delta_o == pytest.approx(validation - training - (1.1 - 0.9))
    assert report.epochs == 1


@pytest.mark.parametrize("setting", ["all", 1, "random"])
def test_modalities_depend_on_the_seed_and_the_client(example, config, setting):
    config.settings["data"]["modalities_per_client"] = setting
    choose = example("client").choose_modalities
    with config.enter():
        chosen = [choose(client_id) for client_id in range(1, 41)]
        assert chosen == [choose(client_id) for client_id in range(1, 41)]
    sizes = {len(modalities) for modalities in chosen}
    assert sizes == {"all": {2}, 1: {1}, "random": {1, 2}}[setting]
    assert {name for names in chosen for name in names} == set(EQUAL) - {"fusion"}


def test_one_modality_for_all_clients_and_the_server(example, config):
    config.settings["data"]["modalities_per_client"] = "gyroscope"
    with config.enter():
        assert example("model").Model().modalities == ["gyroscope"]
        client = new_client(example)
        for client_id in range(1, 9):
            assign(client, client_id, EQUAL)
            assert client.trainer.model.modalities == ["gyroscope"]


@pytest.mark.parametrize("setting", [0, 3, "some"])
def test_impossible_number_of_modalities_is_refused(example, config, setting):
    config.settings["data"]["modalities_per_client"] = setting
    with config.enter(), pytest.raises(ValueError, match="modalities_per_client"):
        example("client").choose_modalities(1)


def test_validation_data_is_fixed_and_not_trained_on(example, config):
    with config.enter():
        client = new_client(example)
        context = assign(client, 1, EQUAL)
        validation = context.state["validation"]
        training = context.sampler.indices
        assert context.sampler.num_samples() == len(training) == 40
        assert sorted(context.sampler.get().indices) == sorted(training)
        assert len(set(validation) | set(training)) == 50
        assign(client, 2, EQUAL)
        assert context.state["validation"] != validation
        assign(client, 1, EQUAL, current_round=2)
        assert context.state["validation"] == validation


def test_missing_modality_stays_as_received(example, config):
    config.settings["data"]["modalities_per_client"] = 1
    with config.enter():
        client = new_client(example)
        received = client.algorithm.extract_weights()
        report, weights = play(client, received, 1)
        (present,) = client.trainer.model.modalities
        (missing,) = set(EQUAL) - {present, "fusion"}

        assert set(report.z) == {present, "fusion"}
        assert sum(report.z.values()) == pytest.approx(1)
        # The two losses share the weight of the third one.
        used = client.trainer.context.state["z"]
        assert used == pytest.approx({present: 0.5, "fusion": 0.5})
        for name, weight in weights.items():
            same = torch.equal(weight, received[name])
            assert same == (missing in name), name


def test_server_sends_z_and_the_client_trains_with_it(example, config):
    config.settings["parameters"]["optimizer"]["weight_decay"] = 0.0
    with config.enter():
        server = example("server").Server()
        assert server.customize_server_response({}, 1)["z"] == pytest.approx(EQUAL)
        only = {"accelerometer": 1.0, "gyroscope": 0.0, "fusion": 0.0}
        server.weights_aggregated([SimpleNamespace(report=SimpleNamespace(z=only))])
        z = server.customize_server_response({}, 1)["z"]
        assert z == only

        client = new_client(example)
        received = client.algorithm.extract_weights()
        _, weights = play(client, received, 1, z, current_round=2)
        for name, weight in weights.items():
            same = torch.equal(weight, received[name])
            assert same == ("accelerometer" not in name), name


def test_client_without_any_received_weight_uses_equal_shares(example, config, caplog):
    config.settings["data"]["modalities_per_client"] = 1
    caplog.set_level("INFO")
    with config.enter():
        client = new_client(example)
        (present,) = assign(client, 1, EQUAL).trainer.model.modalities
        z = {name: float(name not in (present, "fusion")) for name in EQUAL}
        play(client, client.algorithm.extract_weights(), 1, z)
        assert client.trainer.context.state["z"] == {present: 0.5, "fusion": 0.5}
    assert "equal shares" in caplog.text


@pytest.mark.parametrize(
    "gains, enabled, expected",
    [
        # 0.2 / (2 * 0.1^2) = 10 and 0.1 / (2 * 0.2^2) = 1.25, so 8/9 and 1/9.
        ((0.2, 0.1), True, 8 / 9 * 1 + 1 / 9 * 10),
        # 10 and 30 samples.
        ((-0.2, -0.1), True, 1 / 4 * 1 + 3 / 4 * 10),
        ((0.2, 0.1), False, 1 / 4 * 1 + 3 / 4 * 10),
    ],
)
def test_equation_14(example, config, gains, enabled, expected):
    config.settings["algorithm"]["blend_clients"] = enabled
    updates = [
        SimpleNamespace(
            client_id=index,
            report=SimpleNamespace(num_samples=samples, delta_g=gain, delta_o=overfit),
        )
        for index, samples, gain, overfit in zip((1, 2), (10, 30), gains, (0.1, 0.2))
    ]
    models = [{"w": torch.tensor([1.0])}, {"w": torch.tensor([10.0])}]
    with config.enter():
        average = asyncio.run(
            example("server")
            .HGBAggregationStrategy()
            .aggregate_weights(
                updates, {"w": torch.tensor([0.0])}, models, ServerContext()
            )
        )
    assert average["w"].item() == pytest.approx(expected)


@pytest.mark.parametrize("enabled", [False, True])
def test_order_of_arrival_does_not_change_the_result(example, config, enabled):
    config.settings["algorithm"]["blend_clients"] = enabled
    config.settings["server"]["do_test"] = False
    generator = torch.Generator().manual_seed(1)
    numbers = torch.rand(6, 5, generator=generator).tolist()

    def results(order):
        with config.enter():
            torch.manual_seed(1)
            server = example("server").Server(
                model=example("model").Model,
                aggregation_strategy=example("server").HGBAggregationStrategy(),
            )
            server.configure()
            received = server.algorithm.extract_weights()
            server.updates = [
                SimpleNamespace(
                    client_id=index,
                    payload={
                        name: weight * (1 + numbers[index][0])
                        for name, weight in received.items()
                    },
                    report=SimpleNamespace(
                        num_samples=10 + index,
                        processing_time=0,
                        training_time=0,
                        comm_time=0,
                        delta_g=numbers[index][0],
                        delta_o=numbers[index][1],
                        z=dict(zip(EQUAL, numbers[index][2:])),
                    ),
                )
                for index in order
            ]
            asyncio.run(server._process_reports())
            return server.z, server.algorithm.extract_weights()

    z, weights = results([0, 1, 2, 3, 4, 5])
    for order in ([5, 4, 3, 2, 1, 0], [3, 0, 5, 1, 4, 2]):
        other_z, other_weights = results(order)
        assert other_z == z
        for name, weight in other_weights.items():
            assert torch.equal(weight, weights[name]), name


def test_resumed_run_continues_with_the_weights_of_the_losses(example, config):
    def new_server():
        return example("server").Server(model=example("model").Model)

    with config.enter():
        server = new_server()
        server.z = z = dict(zip(EQUAL, (0.1, 0.2, 0.7)))
        server.save_extra(3)
        resumed = new_server()
        assert resumed.z == EQUAL
        resumed.load_extra(3)
        assert resumed.z == z


def test_result_does_not_depend_on_the_process(example, config):
    """A reused trainer and a training process of its own change nothing."""
    config.settings["data"]["modalities_per_client"] = "random"

    def results(reuse):
        with config.enter():
            client = new_client(example)
            received = client.algorithm.extract_weights()
            played = []
            for client_id, current_round in ((1, 1), (2, 1), (1, 2)):
                if not reuse:
                    client = new_client(example)
                played.append(
                    play(client, received, client_id, current_round=current_round)
                )
            return played

    expected = results(reuse=False)
    assert {len(report.z) for report, _ in expected} == {2, 3}
    shared = results(reuse=True)
    config.settings["trainer"]["max_concurrency"] = 1
    for other in (shared, results(reuse=True)):
        for (report, weights), (known, known_weights) in zip(other, expected):
            assert (report.z, report.delta_g, report.delta_o, report.num_samples) == (
                known.z,
                known.delta_g,
                known.delta_o,
                known.num_samples,
            )
            for name, weight in weights.items():
                assert torch.equal(weight, known_weights[name]), name


def test_datasource_reads_sensors_axes_and_labels(example, temp_config, tmp_path):
    """Each file becomes one axis of one modality."""
    source = example("datasource")
    folder = tmp_path / "data/UCI_HAR"
    folder.mkdir(parents=True)
    temp_config.params["data_path"] = str(tmp_path / "data")
    with zipfile.ZipFile(folder / "UCI HAR Dataset.zip", "w") as files:
        for split, count in (("train", 2), ("test", 1)):
            top = f"UCI HAR Dataset/{split}"
            files.writestr(f"{top}/y_{split}.txt", "6\n1\n"[: 2 * count])
            for number, sensor in enumerate(("total_acc", "body_gyro")):
                for axis, letter in enumerate("xyz"):
                    rows = [
                        " ".join([f"{100 * row + 10 * number + axis:e}"] * 128)
                        for row in range(count)
                    ]
                    files.writestr(
                        f"{top}/Inertial Signals/{sensor}_{letter}_{split}.txt",
                        "\n".join(rows),
                    )
    # An archive with this mark is complete, so there is no download.
    (folder / f"{source.URL.split('/')[-1]}.complete").touch()

    data = source.DataSource()
    inputs, labels = data.get_train_set().tensors
    assert inputs.shape == (2, 2, 3, 128) and inputs.dtype == torch.float32
    assert inputs[1, :, :, 5].tolist() == [[100, 101, 102], [110, 111, 112]]
    assert labels.tolist() == data.targets().tolist() == [5, 0]
    assert len(data.get_test_set()) == 1 and len(data.classes()) == 6
