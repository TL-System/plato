"""Behavioral checks for maintained example input and scalar boundaries."""

import asyncio
import importlib.util
import math
import sys
import tomllib
from collections import OrderedDict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from plato.clients import simple
from plato.clients.strategies import ClientContext
from plato.clients.strategies.unlearning import UnlearningLifecycleStrategy
from plato.config import Config
from plato.samplers import registry as samplers
from plato.servers.strategies.aggregation.fedavg import FedAvgAggregationStrategy
from tests.integration.utils import configure_environment

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_patched_module_keeps_torch_parameter_iteration(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    modules = load_module(
        "dlg_modules", EXAMPLES / "gradient_leakage_attacks/utils/modules.py"
    )
    layer = torch.nn.Linear(2, 1)
    model = modules.PatchedModule(layer)
    assert list(model.parameters()) == list(layer.parameters())
    inputs = torch.ones(1, 2)
    external = OrderedDict(
        (name, torch.zeros_like(p)) for name, p in model.parameter_dict.items()
    )
    torch.testing.assert_close(model(inputs, external), torch.zeros(1, 1))
    torch.testing.assert_close(model(inputs), layer(inputs))


@pytest.fixture
def knot_module(temp_config, monkeypatch):
    # The optional clustering solver has its own qualification profile.
    unlearning = load_module(
        "fedunlearning_server", EXAMPLES / "unlearning/knot/fedunlearning_server.py"
    )
    cvxopt = ModuleType("cvxopt")

    def matrix(values, size=None):
        array = np.asarray(values)
        return array if size is None else array.reshape(size, order="F")

    setattr(cvxopt, "matrix", matrix)
    monkeypatch.setitem(sys.modules, "fedunlearning_server", unlearning)
    monkeypatch.setitem(sys.modules, "cvxopt", cvxopt)
    monkeypatch.setitem(sys.modules, "solver", ModuleType("solver"))
    return load_module(
        "knot_boundary_server", EXAMPLES / "unlearning/knot/knot_server.py"
    )


def knot_server(module):
    server = module.Server.__new__(module.Server)
    server.clusters = {1: None, 2: None}
    server.num_clusters = 2
    server.clients_similarity = {1: 0.25, 2: 0.75}
    return server


def configured_knot_server(
    knot_module, optimized=False, model=lambda: torch.nn.Linear(1, 1, bias=False)
):
    algorithm = load_module(
        "knot_algorithm", EXAMPLES / "unlearning/knot/knot_algorithm.py"
    )
    Config().server.clusters = 2
    Config().server.do_test = False
    Config().server.do_optimized_clustering = optimized
    Config().clients.data_deletion_round = 4 if optimized else 2
    Config().clients.clients_requesting_deletion = [1]
    server = knot_module.Server(model=model, algorithm=algorithm.Algorithm)
    if not optimized:
        server.clusters = {1: 0, 2: 1}
    server.configure()
    # Exercise best-model selection without fetching a test dataset.
    Config().server.do_test = True
    server.training_will_start()
    return server


def knot_payload(server, client_id):
    server.selected_client_id = client_id
    payload = server.customize_server_payload(server.algorithm.extract_weights())
    return payload["weight"].item()


def knot_update(client_id, value, staleness=0, samples=1):
    return SimpleNamespace(
        client_id=client_id,
        staleness=staleness,
        report=SimpleNamespace(num_samples=samples, training_time=client_id),
        payload={"weight": torch.tensor([[value]])},
    )


@pytest.fixture(params=["knot", "fedunlearning"])
def unlearning_modules(request, knot_module, monkeypatch):
    example = request.param
    folder = EXAMPLES / "unlearning" / example
    module = knot_module
    reporting = None
    if example == "fedunlearning":
        # The optional membership inference dependencies are outside this test.
        from plato.servers import fedavg

        mia_client = load_module("mia_client", folder / "lib_mia/mia_client.py")
        reporting = mia_client.FedUnlearningReportingStrategy
        lib_mia = SimpleNamespace(mia_server=fedavg)
        monkeypatch.setitem(sys.modules, "lib_mia", lib_mia)
        module = load_module("fedunlearning_server", folder / "fedunlearning_server.py")
    return module, reporting


def test_unlearning_rejects_resume_at_startup(unlearning_modules):
    module, _ = unlearning_modules
    Config().server.clusters = 2
    Config.args.resume = True
    with pytest.raises(
        SystemExit, match="selection and rollback history.*without --resume"
    ):
        module.Server()
    assert not any(Path(Config.params["checkpoint_path"]).iterdir())


def test_only_knot_accepts_asynchronous_mode(unlearning_modules, knot_module):
    module, _ = unlearning_modules
    Config().server.clusters = 2
    Config().server.synchronous = False
    if module is knot_module:
        module.Server()
    else:
        with pytest.raises(SystemExit, match="late updates.*deleted data"):
            module.Server()


@pytest.mark.parametrize("mia_eval", [None, False, True])
def test_sample_numbers_leave_the_client_only_for_the_attack(
    temp_config, monkeypatch, mia_eval
):
    folder = EXAMPLES / "unlearning/fedunlearning/lib_mia"
    package = ModuleType("lib_mia")
    package.__path__ = [str(folder)]
    attack = SimpleNamespace(launch_attack=None, train_attack_model=None)
    monkeypatch.setitem(sys.modules, "lib_mia", package)
    monkeypatch.setitem(sys.modules, "lib_mia.mia", attack)
    if mia_eval is not None:
        Config().server.mia_eval = mia_eval
    client = load_module("lib_mia.mia_client", folder / "mia_client.py")
    server = load_module("lib_mia.mia_server", folder / "mia_server.py").Server()

    sampler = SimpleNamespace(subset_indices=[1, 2], deleted_subset_indices=[3])
    context = ClientContext()
    context.sampler = sampler
    report = client.FedUnlearningReportingStrategy().build_report(
        context, SimpleNamespace(num_samples=2)
    )
    server.weights_aggregated([SimpleNamespace(client_id=1, report=report)])

    if mia_eval:
        assert (report.indices, report.deleted_indices) == ([1, 2], [3])
        assert server.sample_indices == {
            1: {"learned_indices": [1, 2], "unlearned_indices": [3]}
        }
    else:
        assert vars(report) == {"num_samples": 2}
        assert server.sample_indices == {}


@pytest.mark.parametrize("unlearning_modules", ["fedunlearning"], indirect=True)
@pytest.mark.parametrize("metric, score", [("accuracy", 0.9), ("perplexity", 2)])
@pytest.mark.parametrize("rollback", [True, False])
def test_fedunlearning_retrains_before_stopping_at_target(
    unlearning_modules, metric, score, rollback
):
    module, _ = unlearning_modules
    Config().clients.data_deletion_round = 2
    Config().clients.clients_requesting_deletion = [1]
    Config().server.do_test = False
    Config().trainer.rounds = 5
    if metric == "perplexity":
        Config().trainer.model_name = "org/tiny-model"
    setattr(Config().trainer, f"target_{metric}", score)
    server = module.Server(model=lambda: torch.nn.Linear(1, 1))
    server.init_trainer()
    server.trainer.testing_strategy.metric = metric
    server.trainer.testing_strategy.higher_is_better = metric == "accuracy"
    server.configure()
    # Stop on a server score without fetching a test dataset.
    Config().server.do_test = True
    server.training_will_start()
    server._close = AsyncMock()
    server.current_round = 1
    server.clients_selected([1 if rollback else 2])

    server.current_round = 2
    server.accuracy = score
    server.clients_processed()
    asyncio.run(server.wrap_up())
    assert server.current_round == (0 if rollback else 2)
    assert server._close.await_count == (0 if rollback else 1)

    if rollback:
        # The retrained model can still end the run.
        server.current_round = 1
        server.accuracy = score
        server.clients_processed()
        asyncio.run(server.wrap_up())
        server._close.assert_awaited_once()


@pytest.mark.parametrize("first_round", [1, 2, 3])
def test_unlearning_filters_the_assigned_partition(
    unlearning_modules, knot_module, first_round
):
    module, reporting = unlearning_modules
    Config().clients.comm_simulation = False
    Config().clients.data_deletion_round = 2
    Config().clients.clients_requesting_deletion = [1]
    Config().clients.deleted_data_ratio = 0.25
    Config().server.do_test = False
    if module is knot_module:
        Config().data.sampler = "noniid"
        Config().data.partition_size = 8
        server = configured_knot_server(module)
    else:
        # Like the shipped MNIST example, the IID partition repeats samples.
        Config().data.partition_size = 16
        server = module.Server(model=lambda: torch.nn.Linear(1, 1))
        server.configure()
        server.training_will_start()

    data = SimpleNamespace(
        get_train_set=lambda: range(16),
        num_train_examples=lambda: 16,
        targets=lambda: np.arange(16) % 2,
        classes=lambda: range(2),
    )
    original = set(samplers.get(data, 1).get())
    control = sorted(samplers.get(data, 2).get())

    def worker():
        return simple.Client(
            model=lambda: torch.nn.Linear(1, 1),
            datasource=lambda: data,
            lifecycle_strategy=UnlearningLifecycleStrategy(),
            reporting_strategy=reporting() if reporting else None,
        )

    def assign(client, client_id):
        response = server.customize_server_response(
            {
                "id": client_id,
                "current_round": server.current_round,
                "session_id": "test",
            },
            client_id,
        )
        core = client._require_composable()
        asyncio.run(core.on_payload_to_arrive(response))
        return sorted(client.sampler.get())

    server.current_round = 1
    if first_round == 1:
        server.clients_selected([1])
        assert set(assign(worker(), 1)) == original
    server.current_round = 2
    at_deletion = None
    if first_round <= 2:
        server.clients_selected([1])
        at_deletion = assign(worker(), 1)
    server.clients_processed()
    if first_round > 1:
        assert server.current_round == 2
        assert not getattr(server, "rollback_round", {})
    elif module is knot_module:
        assert server.rollback_round == {0: 0}
    else:
        assert server.current_round == 0

    # A fresh worker can receive a replayed round below the deletion round.
    server.current_round += 1
    client = worker()
    retained = assign(client, 1)
    if at_deletion is not None:
        assert retained == at_deletion
    assert len(set(retained)) == 6
    assert set(retained) < original
    assert len(retained) == 0.75 * Config().data.partition_size
    assert client.sampler.num_samples() == len(retained)
    if module is not knot_module:
        assert set(client.sampler.deleted_subset_indices) == original - set(retained)
    assert assign(client, 2) == control
    server.current_round += 1
    assert assign(client, 1) == retained


@pytest.mark.parametrize(
    "metric, scores",
    [("accuracy", (0.9, 0.6)), ("perplexity", (2, 4)), ("perplexity", (100, 1200))],
)
@pytest.mark.parametrize("delete_all", [False, True])
def test_knot_rollback_invalidates_cluster_scores(
    knot_module, metric, scores, delete_all
):
    Config().server.window_size = 1
    server = configured_knot_server(knot_module)
    server.trainer.testing_strategy.metric = metric
    server.trainer.testing_strategy.higher_is_better = metric == "accuracy"
    setattr(Config().trainer, f"target_{metric}", 0.5 if metric == "accuracy" else 1500)
    setattr(Config().trainer, f"target_{metric}_std", 0.01)
    Config().clients.clients_requesting_deletion = [1, 2] if delete_all else [1]
    initial = server.algorithm.extract_weights()["weight"].item()
    server.current_round = 1
    server.clients_selected([1, 2])
    server.algorithm.load_weights(knot_update(1, 9.0).payload, cluster_id=0)
    server.algorithm.load_weights(knot_update(2, 7.0).payload, cluster_id=1)
    server.clustered_test_accuracy = {0: scores[0], 1: scores[1]}

    server.current_round = 2
    server.weights_aggregated([])
    assert server.algorithm.extract_weights()["weight"].item() == 9.0
    server.accuracy = scores[0]
    server.clients_processed()
    # The reported score belongs to the model selected after the rollback.
    expected = math.nan if delete_all else scores[1]
    assert server.accuracy == pytest.approx(expected, nan_ok=True)
    # Stop at the round limit or because the unaffected cluster is stable.
    Config().trainer.rounds = 2 if delete_all else 5
    server._close = AsyncMock(side_effect=server.trainer.save_model)
    asyncio.run(server.wrap_up())
    server._close.assert_awaited()
    server.trainer.load_model()
    assert server.algorithm.extract_weights()["weight"].item() == (
        initial if delete_all else 7.0
    )
    assert server.clustered_test_accuracy == pytest.approx(
        {0: math.nan, 1: expected}, nan_ok=True
    )
    assert list(server.recent_global_accuracies) == pytest.approx(
        [expected], nan_ok=True
    )


def test_knot_compares_scores_without_a_target(knot_module):
    server = configured_knot_server(knot_module)
    server.trainer.testing_strategy.higher_is_better = False
    server.trainer.testing_strategy.metric = "perplexity"
    server.clustered_test_accuracy = {0: 4.0, 1: 2.0}
    assert server._select_evaluation_model() == 1


def test_knot_waits_for_a_stable_window_even_at_zero(knot_module):
    Config().server.window_size = 2
    Config().trainer.update(rounds=5, target_accuracy=0, target_accuracy_std=0.1)
    server = configured_knot_server(knot_module)
    server._close = AsyncMock()
    for index, score in enumerate([0.5, 0.0, 0.0], start=1):
        server.current_round = index
        server.accuracy = server.clustered_test_accuracy[1] = score
        asyncio.run(server.wrap_up())
        assert server._close.await_count == int(index == 3)


def test_knot_needs_no_new_std_setting_for_a_custom_score(knot_module):
    Config().server.window_size = 1
    server = configured_knot_server(knot_module)
    server.trainer.testing_strategy.metric = "reward"
    Config().trainer.update(rounds=5, target_reward=-1)
    server._close = AsyncMock()
    server.current_round = 1
    server.clustered_test_accuracy = {0: -2.0, 1: -1.0}
    server.accuracy = -1.0
    assert server._select_evaluation_model() == 1
    asyncio.run(server.wrap_up())
    server._close.assert_awaited_once()


class TiedModel(torch.nn.Module):
    """A language model's shared input embedding and output layer."""

    def __init__(self):
        super().__init__()
        self.wte = torch.nn.Embedding(3, 2)
        self.lm_head = torch.nn.Linear(2, 3, bias=False)
        self.lm_head.weight = self.wte.weight


@pytest.mark.parametrize("optimized", [False, True])
def test_knot_trains_tied_models(knot_module, optimized):
    Config().trainer.model_name = "org/tiny-model"
    server = configured_knot_server(knot_module, optimized, TiedModel)
    knot_module.solver.solve = lambda *_: [[0, 1], [1, 0]]
    # Optimized clustering trains one shared model for the first two rounds.
    for current_round in range(1, 4 if optimized else 2):
        server.current_round = current_round
        server.updates = []
        for client_id in (1, 2):
            server.selected_client_id = client_id
            sent = server.customize_server_payload(server.algorithm.extract_weights())
            assert list(sent) == ["wte.weight"]
            update = knot_update(client_id, 0.0)
            update.payload = {"wte.weight": sent["wte.weight"] + client_id}
            server.updates.append(update)
        server.clients_selected([1, 2])
        asyncio.run(server._aggregate_reports())
        server.clients_processed()
        server.save_to_checkpoint()

    for update in server.updates:
        model = server.algorithm.models[server.clusters[update.client_id]]
        for value in model.state_dict().values():
            torch.testing.assert_close(value, update.payload["wte.weight"])
    with pytest.raises(RuntimeError, match="Unexpected key"):
        server.algorithm.load_weights({"typo": torch.ones(1)}, cluster_id=0)


@pytest.mark.parametrize("optimized", [False, True])
def test_knot_aggregates_first_two_rounds(knot_module, optimized):
    server = configured_knot_server(knot_module, optimized)
    initial = server.algorithm.extract_weights()["weight"].item()
    server.current_round = 1
    assert [knot_payload(server, i) for i in (1, 2)] == [initial, initial]
    server.clients_selected([1, 2])
    server.updates = [knot_update(1, 3.0), knot_update(2, 7.0)]
    asyncio.run(server._aggregate_reports())
    server.clients_processed()
    server.save_to_checkpoint()

    server.current_round = 2
    assert [knot_payload(server, i) for i in (1, 2)] == pytest.approx(
        [5, 5] if optimized else [3, 7]
    )
    server.clients_selected([1, 2])
    knot_module.solver.solve = lambda *_: [[0, 1], [1, 0]]
    asyncio.run(server._aggregate_reports())
    server.clients_processed()
    if optimized:
        assert server.clients_similarity == pytest.approx({1: 0.0, 2: 1.0})
        assert server.clusters == {1: 1, 2: 0}
        assert server.round_first_selected == {}
    else:
        assert server.rollback_round == {0: 0}
    server.current_round = 3
    assert [knot_payload(server, i) for i in (1, 2)] == pytest.approx(
        [initial, initial] if optimized else [initial, 7]
    )


@pytest.mark.parametrize("mode", ["simulated", "real", "synchronous"])
def test_knot_trains_all_clients_twice_with_fewer_workers(
    knot_module, monkeypatch, mode
):
    Config().clients.total_clients = 5
    Config().clients.per_round = 3
    Config().trainer.rounds = 5
    Config().server.synchronous = mode == "synchronous"
    Config().server.simulate_wall_time = mode == "simulated"
    Config().server.minimum_clients_aggregated = 3
    server = configured_knot_server(knot_module, optimized=True)
    Config().server.do_test = False
    knot_module.solver.solve = lambda *_: [[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]]
    assert server.uplink_bandwidth == pytest.approx(100 / 5)
    sent, rounds = [], []

    async def send(sid, client_id):
        server.selected_client_id = client_id
        server.customize_server_payload(server.algorithm.extract_weights())
        sent.append((server.current_round, client_id))

    async def aggregate():
        rounds.append(sorted(update.client_id for update in server.updates))
        await server._aggregate_reports()
        server.clients_processed()

    monkeypatch.setattr(server, "_send_assignment", send)
    monkeypatch.setattr(server, "_process_reports", aggregate)
    monkeypatch.setattr(server, "_periodic", AsyncMock())

    async def scenario():
        server.clients = {"a": 1, "b": 2, "c": 3}  # One worker for each regular place
        await server._select_clients()
        while server.current_round < 4:
            sid, client_id = next(iter(server._session_assignments.items()))
            update = knot_update(client_id, float(client_id))
            vars(update.report).update(
                client_id=client_id, processing_time=0, comm_time=0
            )
            server.reports[sid] = update.report
            server.client_payload[sid] = update.payload
            server._inbound_transfers[sid] = Mock(buffered_bytes=0)
            await server.process_client_info(client_id, sid)

    asyncio.run(scenario())
    for number in (1, 2):
        chosen = [client_id for current, client_id in sent if current == number]
        assert sorted(chosen) == [1, 2, 3, 4, 5]
    assert rounds[:2] == [[1, 2, 3, 4, 5]] * 2
    assert len(rounds[2]) == 3 and set(server.clusters.values()) == {0, 1}
    assert server.uplink_bandwidth == pytest.approx(100 / 3)
    assert not server._batched


def test_knot_untrained_cluster_keeps_initial_weights(knot_module):
    server = configured_knot_server(knot_module)
    server.current_round = 1
    initial = knot_payload(server, 1)
    server.updates = [knot_update(1, 3.0)]
    asyncio.run(server._aggregate_reports())
    assert server.algorithm.extract_weights()["weight"].item() == pytest.approx(3)
    server.save_to_checkpoint()
    server.current_round = 2
    assert knot_payload(server, 2) == initial


@pytest.mark.parametrize("rollback", [False, True])
def test_knot_late_update_uses_sent_model_unless_rolled_back(knot_module, rollback):
    server = configured_knot_server(knot_module)
    server.clusters[2] = 0
    Config().clients.data_deletion_round = 2 if rollback else 4
    server.current_round = 1
    server.clients_selected([1])
    server.current_round = 2
    first = knot_payload(server, 1)
    late = knot_payload(server, 2)
    server.clients_selected([1, 2])
    server.updates = [knot_update(1, first + 3)]
    asyncio.run(server._aggregate_reports())
    server.clients_processed()
    server.save_to_checkpoint()

    server.current_round = 3
    current = knot_payload(server, 1)
    server.updates = [
        knot_update(1, current + 2),
        knot_update(2, late + 6, staleness=1, samples=3),
    ]
    asyncio.run(server._aggregate_reports())
    # The late delta contributes 3/4 of the weight unless it predates rollback.
    result = server.algorithm.extract_weights(client_id=1)["weight"].item()
    assert result == pytest.approx(first + (2 if rollback else 8))


@pytest.mark.parametrize("target", [{}, {"accuracy": 0.9}, {"perplexity": 2}])
def test_knot_closes_once_at_the_round_limit(knot_module, monkeypatch, target):
    Config().server.clusters = 2
    Config().server.window_size = 1
    for metric, value in target.items():
        setattr(Config().trainer, f"target_{metric}", value)
        setattr(Config().trainer, f"target_{metric}_std", 0.01)
    server = knot_module.Server()
    server.trainer = SimpleNamespace(
        testing_strategy=SimpleNamespace(
            metric=next(iter(target), "accuracy"),
            higher_is_better="perplexity" not in target,
        )
    )
    monkeypatch.setattr(server, "save_to_checkpoint", lambda: None)
    close = AsyncMock()
    monkeypatch.setattr(server, "_close", close)
    server.current_round = Config().trainer.rounds
    # The score meets the target in the last round, if there is a target.
    server.accuracy = next(iter(target.values()), 0.5)
    server.clustered_test_accuracy[1] = server.accuracy
    asyncio.run(server.wrap_up())
    close.assert_awaited_once()


def test_knot_purchase_builds_model_and_optimizer():
    from plato.models import registry
    from plato.trainers import optimizers

    config = EXAMPLES / "unlearning/knot/knot_purchase.toml"
    with configure_environment(tomllib.loads(config.read_text())):
        model = registry.get()
        optimizer = optimizers.get(model)
        assert model(torch.zeros(1, 600)).shape == (1, 100)
        assert optimizer.param_groups[0]["lr"] == 0.01
        assert optimizer.param_groups[0]["momentum"] == 0.9


def test_knot_solver_assignment_uses_python_scalar_ids(knot_module):
    server = knot_server(knot_module)
    observed = []
    server.algorithm = SimpleNamespace(init_clusters=observed.append)
    server._convert_from_solver(np.array([[0, 1], [1, 0]], dtype=np.int64))
    assert server.clusters == {2: 0, 1: 1}
    assert all(
        type(key) is int and type(value) is int
        for key, value in server.clusters.items()
    )
    assert observed == [server.clusters]


@pytest.mark.parametrize("value", [None, "0.5", float("nan"), float("inf")])
def test_knot_rejects_incomplete_similarity_population(knot_module, value):
    server = knot_server(knot_module)
    server.clients_similarity[2] = value
    with pytest.raises(ValueError, match="similarity for every client"):
        server._convert_to_solver({1: 1.0, 2: 2.0})


@pytest.mark.parametrize("value", [None, "1", float("nan"), float("inf")])
def test_knot_rejects_invalid_training_times(knot_module, value):
    server = knot_server(knot_module)
    with pytest.raises(ValueError, match="training times"):
        server._convert_to_solver({1: 1.0, 2: value})


def test_knot_rejects_empty_population_and_zero_clusters(knot_module):
    server = knot_server(knot_module)
    with pytest.raises(ValueError, match="nonempty client population"):
        server._convert_to_solver({})
    server.num_clusters = 0
    with pytest.raises(ValueError, match="positive cluster count"):
        server._convert_to_solver({1: 1.0, 2: 2.0})


@pytest.mark.filterwarnings("error::PendingDeprecationWarning")
def test_knot_numeric_conversion_preserves_distance_matrix(knot_module):
    server = knot_server(knot_module)
    actual = server._convert_to_solver({1: np.float64(1), 2: np.float64(3)})
    expected = [np.hypot(0, 0), np.hypot(1, 0.25), np.hypot(2, 0.5), np.hypot(1, 0.25)]
    assert np.asarray(actual).ravel(order="F") == pytest.approx(expected)


@pytest.fixture
def feddf_modules(temp_config, monkeypatch):
    directory = EXAMPLES / "server_aggregation/feddf"
    monkeypatch.syspath_prepend(str(directory))
    # Load siblings with their real identities, retaining the production imports.
    modules = {}
    for name in (
        "feddf_utils",
        "feddf_algorithm",
        "feddf_server_strategy",
        "feddf_server",
    ):
        module = load_module(name, directory / (name + ".py"))
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
    return modules


class UnsizedProxy(Dataset):
    def __getitem__(self, index):
        return torch.ones(2)


def test_feddf_rejects_unsized_proxy_before_sampling_or_distillation(feddf_modules):
    dataset = UnsizedProxy()
    with pytest.raises(TypeError, match="sized proxy dataset"):
        feddf_modules["feddf_utils"].select_proxy_subset(dataset, size=1, seed=17)
    algorithm = feddf_modules["feddf_algorithm"].Algorithm.__new__(
        feddf_modules["feddf_algorithm"].Algorithm
    )
    with pytest.raises(TypeError, match="sized proxy dataset"):
        algorithm.distill_weights(
            {},
            torch.ones(1, 2),
            dataset,
            temperature=1,
            distillation_epochs=1,
            distillation_batch_size=1,
            distillation_learning_rate=0.1,
            distillation_optimizer_name="SGD",
            use_cosine_annealing=False,
            shuffle_batches=False,
        )


def test_feddf_rejects_incompatible_aggregation_strategy(feddf_modules):
    server = feddf_modules["feddf_server"].Server.__new__(
        feddf_modules["feddf_server"].Server
    )
    server.aggregation_strategy = FedAvgAggregationStrategy()
    with pytest.raises(TypeError, match="FedDFAggregationStrategy"):
        server.customize_server_payload({})
