"""Actual accepted runtime checkpoint writers and trainer readers agree."""

import asyncio
import copy
import importlib
import pickle
import random
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

from plato import client as client_launcher
from plato.algorithms import fedavg, fedavg_personalized
from plato.clients import edge, simple, split_learning
from plato.clients.strategies import SplitLearningTrainingStrategy
from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.defaults import (
    DefaultCommunicationStrategy,
    DefaultLifecycleStrategy,
)
from plato.clients.strategies.fedavg_personalized import (
    FedAvgPersonalizedPayloadStrategy,
)
from plato.config import Config, TomlConfigLoader
from plato.servers.strategies.aggregation.fedavg import FedAvgAggregationStrategy
from plato.servers.strategies.base import ServerContext
from plato.trainers.composable import ComposableTrainer
from plato.utils.checkpoint_paths import checkpoint_name
from tests.integration.utils import build_minimal_config, configure_environment
from tests.test_utils.fakes import (
    BoundaryClient,
    FakeDatasource,
    IdentityLifecycleStrategy,
    InMemoryReportingStrategy,
    NoOpCommunicationStrategy,
    RecordingPayloadStrategy,
    StaticTrainingStrategy,
)


def make_server(server_type=None):
    from plato.servers.fedavg import Server

    trainer = ComposableTrainer(model=torch.nn.Linear(2, 2))
    trainer.device = "cpu"
    trainer.context.device = torch.device("cpu")
    server = (server_type or Server)()
    server.trainer = trainer
    server.algorithm = fedavg.Algorithm(trainer)
    server.clients = {"worker": 1}
    setattr(server, "sio", SimpleNamespace(emit=AsyncMock()))
    return server


def assignment(server, client_id):
    server._send = AsyncMock()
    asyncio.run(server._send_assignment("worker", client_id))
    return server.sio.emit.await_args.args[1]["response"]


def test_devices_get_the_server_session_before_initialization(tmp_path):
    config = build_minimal_config()
    config["server"]["disable_clients"] = True
    with configure_environment(config, runtime_root=tmp_path):
        server = make_server()
        responses = [assignment(server, i) for i in (1, 2, 1)]
        session_id = Config().params["session_id"]
        assert session_id

    # Each launch loads a new Config in the same folder, including device 1's restart.
    for response in responses:
        with configure_environment(config, runtime_root=tmp_path):
            run_id = Config().params["run_id"]
            seen = []

            def trainer(**kwargs):
                seen.append(("trainer", Config().params.get("session_id")))
                return ComposableTrainer(**kwargs)

            def data():
                seen.append(("data", Config().params.get("session_id")))
                return FakeDatasource()

            class Lifecycle(DefaultLifecycleStrategy):
                def process_server_response(self, context, server_response):
                    # FedSCR needs the trainer on the first response.
                    assert context.trainer is not None
                    seen.append(("response", Config().params["session_id"]))

            client = simple.Client(
                model=torch.nn.Linear(4, 2),
                trainer=trainer,
                datasource=data,
                lifecycle_strategy=Lifecycle(),
            )
            core = client._require_composable()
            client.start_client = partial(core.on_payload_to_arrive, response)
            client_launcher.run(response["id"], None, client=client)
            assert seen == [
                ("trainer", session_id),
                ("response", session_id),
                ("data", session_id),
            ]
            assert Config().params["run_id"] == run_id


def test_standalone_custom_client_waits_for_its_assignment(tmp_path, monkeypatch):
    example = Path(__file__).parents[2] / "examples/customized"
    monkeypatch.syspath_prepend(str(example))
    custom_client = importlib.import_module("custom_client")

    config = TomlConfigLoader(example / "client.toml").load()
    with configure_environment(config, runtime_root=tmp_path):
        Config().args.id = 1

        def connect(client):
            assert client.trainer is None
            response = {"id": 1, "current_round": 1, "session_id": "assigned"}
            core = client._require_composable()
            with pytest.raises(ValueError, match="device identity"):
                asyncio.run(core.on_payload_to_arrive({**response, "id": 2}))
            asyncio.run(core.on_payload_to_arrive(response))
            assert Config().params["session_id"] == "assigned"
            assert isinstance(client.trainer, custom_client.Trainer)

        monkeypatch.setattr(custom_client, "DataSource", FakeDatasource)
        monkeypatch.setattr(custom_client, "_run_client", connect)
        custom_client.main()


def test_edge_forwards_central_session_to_its_clients(tmp_path):
    from plato.servers import fedavg_cs

    config = build_minimal_config()
    config["server"]["disable_clients"] = True
    config["algorithm"].update(cross_silo=True, total_silos=1, local_rounds=1)
    with configure_environment(config, runtime_root=tmp_path):
        central = make_server(fedavg_cs.Server)
        response = assignment(central, 3)
        session_id = Config().params["session_id"]

    with configure_environment(config, runtime_root=tmp_path):
        Config().args.id, Config().args.port = 3, 8003
        local = make_server(fedavg_cs.Server)
        client = edge.Client(local)
        asyncio.run(client._require_composable().on_payload_to_arrive(response))
        assert assignment(local, 1)["session_id"] == session_id


def test_edge_builds_a_private_trainer_before_it_has_a_session(tmp_path):
    from plato.servers import fedavg_cs

    config = build_minimal_config(trainer_type="diff_privacy")
    config["server"].update(disable_clients=True, edge_do_test=False)
    config["trainer"].update(dp_epsilon=8.0, dp_delta=1e-5, dp_max_grad_norm=1.0)
    config["algorithm"].update(cross_silo=True, total_silos=1, local_rounds=1)
    with configure_environment(config, runtime_root=tmp_path):
        Config().args.id, Config().args.port = 3, 8003
        local = fedavg_cs.Server(
            model=lambda: torch.nn.Linear(2, 2), datasource=FakeDatasource
        )
        assert "session_id" not in Config().params
        local.configure()
        assert local.trainer is not None


@pytest.mark.parametrize(
    "example",
    [
        "personalized_fl/ditto",
        "personalized_fl/apfl",
        "personalized_fl/fedala",
        "customized_client_training/scaffold",
    ],
)
def test_running_device_forgets_its_state_only_for_a_new_run(
    tmp_path, monkeypatch, example
):
    folder = Path(__file__).parents[2] / "examples" / example
    monkeypatch.syspath_prepend(str(folder))
    trainer_type = importlib.import_module(f"{folder.name}_trainer").Trainer
    built, hook_trainers = [], []

    def build_trainer(**kwargs):
        built.append(trainer_type(**kwargs))
        return built[-1]

    class Lifecycle(DefaultLifecycleStrategy):
        def process_server_response(self, context, server_response):
            hook_trainers.append(context.trainer)

    config = build_minimal_config()
    config["server"]["disable_clients"] = True
    with configure_environment(config, runtime_root=tmp_path):
        Config().args.id = 1
        client = simple.Client(
            model=lambda: torch.nn.Linear(2, 2),
            datasource=FakeDatasource,
            trainer=build_trainer,
            lifecycle_strategy=Lifecycle(),
        )
        client_launcher._prepare_client(client)

        def assign(session_id):
            response = {"id": 1, "current_round": 1, "session_id": session_id}
            asyncio.run(client._require_composable().on_payload_to_arrive(response))
            trainer = client.require_trainer()
            # Nothing may still use the trainer of an earlier run.
            assert client.algorithm.trainer is trainer
            assert hook_trainers[-1] is trainer
            for pipeline in (client.inbound_processor, client.outbound_processor):
                assert all(p.trainer is trainer for p in pipeline.processors)
            return trainer

        first = assign("first")
        datasource = client.datasource
        assert assign("first") is first
        second = assign("second")
        assert second is not first
        assert second.model_update_strategy is not first.model_update_strategy
        assert first.context.session_id == "first"
        assert second.context.session_id == "second"
        assert built == [first, second]
        assert client.datasource is datasource


def test_split_learning_device_forgets_its_layers_in_a_new_run(tmp_path):
    config = build_minimal_config()
    config["server"]["disable_clients"] = True
    config["clients"].update(iteration=3)
    with configure_environment(config, runtime_root=tmp_path):
        Config().args.id = 1
        client = split_learning.Client(
            model=lambda: torch.nn.Linear(2, 2), datasource=FakeDatasource
        )
        strategy = client.training_strategy
        assert isinstance(strategy, SplitLearningTrainingStrategy)

        def layers_after_prompt(session_id):
            response = {"id": 1, "current_round": 1, "session_id": session_id}
            asyncio.run(client._require_composable().on_payload_to_arrive(response))
            model = client.require_trainer().model
            assert isinstance(model, torch.nn.Linear)
            weight = model.weight
            built = weight.detach().clone()
            strategy._load_context(client, client.state["split_learning"])
            return weight, built

        weight, _ = layers_after_prompt("first")
        torch.nn.init.constant_(weight, 5.0)
        strategy._save_context(client, client.state["split_learning"])
        client.state["split_learning"]["iter_left"] = 1
        weight, _ = layers_after_prompt("first")
        assert torch.equal(weight, torch.full((2, 2), 5.0))
        strategy._save_context(client, client.state["split_learning"])

        weight, built = layers_after_prompt("second")
        assert torch.equal(weight, built)
        assert client.state["split_learning"]["iter_left"] == 3


def test_worker_keeps_its_trainer_across_logical_clients(tmp_path):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        client = simple.Client(datasource=FakeDatasource)
        client.comm_simulation = False
        trainers = set()
        for client_id in (1, 2, 1):
            response = {"id": client_id, "current_round": 1, "session_id": "run"}
            asyncio.run(client._require_composable().on_payload_to_arrive(response))
            trainer = client.require_trainer()
            assert trainer.client_id == client_id
            trainers.add(trainer)
        assert len(trainers) == 1


@pytest.mark.parametrize(
    "name", ["lenet5", "org/model", "org_model", "../model", "x" * 240]
)
def test_server_save_resume_restores_round_rng_weights_and_history(tmp_path, name):
    config = build_minimal_config(model_name=name, total_clients=10)
    config["clients"]["per_round"] = 2
    with configure_environment(config, runtime_root=tmp_path):
        server = make_server()
        server.current_round = 10
        expected = copy.deepcopy(server.trainer.model.state_dict())
        server.trainer.run_history.update_metric("round_marker", 10)
        selector = random.Random(9)
        server.context.rng.seed(9)
        pool = list(range(1, 11))
        first = server.choose_clients(pool, 2)
        assert first == selector.sample(pool, 2)
        expected_selections = [selector.sample(pool, 2) for _ in range(5)]
        # Global draws after construction are unrelated to the selector stream.
        random.seed(71)
        for _ in range(7):
            random.random()
        np.random.seed(19)
        server.save_to_checkpoint()
        expected_numpy = np.random.RandomState(19).random_sample()
        server.trainer.model.weight.data.zero_()
        server.trainer.run_history.reset()
        server.current_round = 0
        random.seed(20)
        np.random.seed(30)
        server._resume_from_checkpoint()
        assert server.current_round == 10 and not server.training_started
        assert np.random.random() == expected_numpy
        actual_selections = []
        for _ in range(5):
            random.random()
            actual_selections.append(server.choose_clients(pool, 2))
        assert actual_selections == expected_selections
        for key, value in server.trainer.model.state_dict().items():
            torch.testing.assert_close(value, expected[key])
        assert server.trainer.run_history.get_metric_values("round_marker") == [10]
        root = Path(Config().params["checkpoint_path"])
        assert (
            root / checkpoint_name("checkpoint", name, 10, suffix=".safetensors")
        ).is_file()
        assert all(file.parent == root for file in root.iterdir())


def test_server_simulated_writer_to_actual_supplied_filename_reader(tmp_path):
    config = build_minimal_config(model_name="org/model", total_clients=1)
    with configure_environment(config, runtime_root=tmp_path):
        server = make_server()
        asyncio.run(server._select_clients())
        response = server.sio.emit.call_args_list[0].args[1]["response"]
        filename = Path(response["payload_filename"])
        assert filename.parent == Path(Config().params["checkpoint_path"])
        assert server.comm_overhead == sys.getsizeof(filename.read_bytes()) / 1024**2
        expected = copy.deepcopy(server.trainer.model.state_dict())
        client = BoundaryClient()
        client.configure_strategies(
            lifecycle_strategy=IdentityLifecycleStrategy(),
            payload_strategy=RecordingPayloadStrategy(),
            training_strategy=StaticTrainingStrategy(),
            reporting_strategy=InMemoryReportingStrategy(),
            communication_strategy=NoOpCommunicationStrategy(),
        )
        asyncio.run(client._require_composable().on_payload_to_arrive(response))
        assert not filename.exists()
        assert client.server_payload is not None
        for key, value in client.server_payload.items():
            torch.testing.assert_close(value, expected[key])
        assert client.client_id == 1


def test_simulated_client_writer_and_server_reader_do_not_alias_names(tmp_path):
    config = build_minimal_config(model_name="org/model", total_clients=1)
    with configure_environment(config, runtime_root=tmp_path):
        paths = []
        for name, number in [("org/model", 7), ("org_model", 11)]:
            Config().trainer.model_name = name
            payload = {"weight": torch.tensor([number])}
            context = ClientContext()
            context.client_id = 1
            asyncio.run(DefaultCommunicationStrategy().send_payload(context, payload))
            root = Path(Config().params["checkpoint_path"])
            paths.append(root / checkpoint_name(name, "client", 1, suffix=".pkl"))
            transmitted = paths[-1].read_bytes()
            assert pickle.loads(transmitted)["weight"].item() == number
            server = make_server()
            server.training_clients[1] = {"id": 1, "starting_round": 1, "start_time": 0}
            server._assign_client("worker", 1)
            server.process_client_info = AsyncMock()
            report = SimpleNamespace(client_id=1, num_samples=2)
            asyncio.run(
                server._client_report_arrived("worker", 1, pickle.dumps(report))
            )
            assert server.client_payload["worker"]["weight"].item() == number
            assert server.comm_overhead == sys.getsizeof(transmitted) / 1024**2
            assert not paths[-1].exists()
            server.process_client_info.assert_awaited_once()
        assert paths[0] != paths[1]


def _personalized_round(algorithm, round_id):
    """Accept the current model without modifying its hand-set tensors."""
    trainer = algorithm.require_trainer()
    trainer.current_round = round_id
    trainer.train(torch.utils.data.TensorDataset(torch.ones(1)), [])


def _personalized_upload(algorithm, early=False):
    context = ClientContext()
    context.client_id = algorithm.client_id
    context.algorithm = algorithm
    payload = algorithm.extract_weights()
    report = SimpleNamespace(update_response=early)
    FedAvgPersonalizedPayloadStrategy().outbound_ready(context, report, payload)
    return payload


def test_personalized_exchange_keeps_private_parameters_and_buffers_local(tmp_path):
    config = build_minimal_config()
    config["algorithm"]["local_layer_names"] = ["head"]
    with configure_environment(config, runtime_root=tmp_path):

        def make_algorithm(client_id):
            model = torch.nn.ModuleDict(
                {"body": torch.nn.Linear(2, 2), "head": torch.nn.BatchNorm1d(2)}
            )
            trainer = ComposableTrainer(model=model)
            trainer.set_client_id(client_id)
            algorithm = fedavg_personalized.Algorithm(trainer)
            algorithm.set_client_id(client_id)
            return algorithm

        server, client = make_algorithm(0), make_algorithm(1)
        baseline = server.extract_weights()
        client.load_weights(baseline)
        torch.testing.assert_close(client.require_model().state_dict(), baseline)
        model = client.require_model()
        with torch.no_grad():
            model.body.weight.fill_(2)
            model.head.bias.fill_(3)
            model.head.running_mean.fill_(4)
        _personalized_round(client, 1)
        payload = _personalized_upload(client)
        assert set(payload) == {"body.weight", "body.bias"}
        assert set(client.extract_weights(model)) == set(payload)
        update = SimpleNamespace(report=SimpleNamespace(num_samples=2))
        average = asyncio.run(
            FedAvgAggregationStrategy().aggregate_weights(
                [update], baseline, [payload], ServerContext()
            )
        )
        server.load_weights(average)
        assert torch.all(server.require_model().body.weight == 2)
        for key, value in baseline.items():
            if key.startswith("head."):
                torch.testing.assert_close(
                    server.require_model().state_dict()[key], value
                )
        restored = make_algorithm(1)
        restored.load_weights(server.extract_weights())
        _personalized_round(restored, 2)
        torch.testing.assert_close(
            restored.require_model().state_dict(), model.state_dict()
        )


@pytest.mark.parametrize("unknown", ["hed", "running_mean"])
def test_unmatched_private_parameter_is_an_error(tmp_path, unknown):
    config = build_minimal_config()
    config["algorithm"]["local_layer_names"] = ["bias", unknown]
    with configure_environment(config, runtime_root=tmp_path):
        trainer = ComposableTrainer(model=torch.nn.BatchNorm1d(2))
        with pytest.raises(ValueError, match=unknown):
            algorithm = fedavg_personalized.Algorithm(trainer)
            algorithm.set_client_id(1)
            algorithm.extract_weights()


def test_private_layers_are_scoped_to_the_run_and_method(tmp_path, monkeypatch):
    examples = Path(__file__).resolve().parents[2] / "examples/personalized_fl"
    monkeypatch.syspath_prepend(str(examples / "fedper"))
    monkeypatch.syspath_prepend(str(examples / "fedrep"))
    import fedper_trainer
    import fedrep_trainer

    config = build_minimal_config()
    config["algorithm"].update(
        global_layer_names=["weight"], local_layer_names=["bias"]
    )

    def client(trainer_type, round_id=2):
        trainer = trainer_type(model=torch.nn.Linear(2, 2))
        trainer.set_client_id(1)
        algorithm = fedavg_personalized.Algorithm(trainer)
        algorithm.set_client_id(1)
        algorithm.load_weights({"weight": torch.eye(2), "bias": torch.zeros(2)})
        if round_id is not None:
            _personalized_round(algorithm, round_id)
        return algorithm

    with configure_environment(config, runtime_root=tmp_path) as run:
        run.params["session_id"] = "first"
        fedper = client(fedper_trainer.Trainer, round_id=None)
        with torch.no_grad():
            fedper.require_model().bias.fill_(3)
        _personalized_round(fedper, 1)
        _personalized_upload(fedper)
        fedrep = client(fedrep_trainer.Trainer)
        assert torch.all(fedrep.require_model().bias == 0)

    with configure_environment(config, runtime_root=tmp_path) as run:
        run.params["session_id"] = "first"
        assert torch.all(client(fedper_trainer.Trainer).require_model().bias == 3)
    with configure_environment(config, runtime_root=tmp_path) as run:
        run.params["session_id"] = "second"
        assert torch.all(client(fedper_trainer.Trainer).require_model().bias == 0)


@pytest.mark.parametrize("trailing_separator", [False, True])
def test_actual_personalized_outbound_hook_to_local_layer_reader(
    tmp_path, trailing_separator
):
    config = build_minimal_config(model_name="org/model")
    config["algorithm"]["local_layer_names"] = ["bias"]
    with configure_environment(config, runtime_root=tmp_path):
        if trailing_separator:
            Config().params["model_path"] += "/"
        trainer = ComposableTrainer(model=torch.nn.Linear(2, 2))
        trainer.set_client_id(7)
        algorithm = fedavg_personalized.Algorithm(trainer)
        algorithm.set_client_id(7)
        assert trainer.model is not None
        trainer.model.bias.data.fill_(4)
        with pytest.raises(RuntimeError, match="No accepted"):
            _personalized_upload(algorithm)
        _personalized_upload(algorithm, early=True)
        _personalized_round(algorithm, 1)
        _personalized_upload(algorithm)
        root = Path(Config().params["model_path"])
        name = checkpoint_name("org/model", 7, "state", suffix="")
        assert len(list((root / "private").rglob(f"{name}/1.safetensors"))) == 1
        incoming = {
            name: torch.zeros_like(value)
            for name, value in trainer.model.state_dict().items()
        }
        algorithm.load_weights(incoming)
        _personalized_round(algorithm, 2)
        assert torch.all(trainer.model.bias == 4)
        assert torch.all(trainer.model.weight == 0)
        for filename in (
            "../outside.safetensors",
            str(tmp_path / "outside.safetensors"),
        ):
            with pytest.raises(ValueError, match="within"):
                algorithm.save_local_layers({"bias": trainer.model.bias}, filename)


def test_urgent_snapshot_numeric_selection_and_owned_cleanup_agree(tmp_path):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        trainer = ComposableTrainer(model=torch.nn.Linear(1, 1))
        trainer.set_client_id(7)
        root = Path(Config().params["model_path"])
        for epoch, time, weight in [(9, "9e-06", 9), (10, "1e-05", 10)]:
            assert trainer.model is not None
            trainer.model.weight.data.fill_(weight)
            trainer.save_model(checkpoint_name(7, epoch, time, suffix=".safetensors"))
        assert trainer.obtain_model_at_time(7, 11e-06).weight.item() == 10
        other = root / "8_10_1e-05.safetensors"
        other.write_bytes(b"other client")
        client = BoundaryClient()
        client.client_id = 7
        client._clear_checkpoint_files()
        assert list(root.iterdir()) == [other]
