"""Lifecycle contracts beyond ordinary synchronous FedAvg dispatch."""

import asyncio
import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from plato.config import Config
from plato.servers.strategies.aggregation import (
    FedAsyncAggregationStrategy,
    FedBuffAggregationStrategy,
)
from plato.servers.strategies.base import ClientSelectionStrategy, ServerContext


class LimitedSelection(ClientSelectionStrategy):
    """A strategy whose filter can leave fewer candidates than requested."""

    def __init__(self, limit):
        self.limit = limit

    def select_clients(self, clients_pool, clients_count, context):
        return clients_pool[: self.limit]


def _limited_server(limit):
    from plato.servers import fedavg

    server = fedavg.Server(client_selection_strategy=LimitedSelection(limit))
    server.clients = {"a": 1, "b": 2}
    server._send_assignment = AsyncMock()
    return server


@pytest.mark.parametrize(
    "available, asynchronous, simulated",
    [(0, False, False), (1, False, False), (1, True, False), (0, True, True)],
)
def test_selection_must_allow_round_to_finish(
    temp_config, available, asynchronous, simulated
):
    server = _limited_server(available)
    server.asynchronous_mode = asynchronous
    server.simulate_wall_time = simulated
    server.minimum_clients = 2

    needed = 1 if simulated else 2
    message = rf"LimitedSelection.*{available} of 2.*at least {needed}"
    with pytest.raises(RuntimeError, match=message):
        asyncio.run(server._select_clients())
    server._send_assignment.assert_not_awaited()


def _selecting_server(change):
    """Return a server that changes what its strategy selects."""
    from plato.servers import fedavg

    class Server(fedavg.Server):
        def choose_clients(self, clients_pool, clients_count):
            self.offered = super().choose_clients(clients_pool, clients_count)
            self.context_round = self.context.current_round
            return change(self.offered)

    strategy = LimitedSelection(None)
    strategy.on_clients_selected = Mock()
    server = Server(client_selection_strategy=strategy)
    server.total_clients = 3
    server.clients = {"a": 1, "b": 2}
    server._send_assignment = AsyncMock()
    return server


def test_an_override_can_change_what_the_strategy_selects(temp_config):
    server = _selecting_server(lambda offered: [3, offered[0]])
    asyncio.run(server._select_clients())
    assert server.offered == [1, 2, 3] and server.context_round == 1
    assert [call.args[1] for call in server._send_assignment.await_args_list] == [3, 1]
    server.client_selection_strategy.on_clients_selected.assert_called_once_with(
        [3, 1], server.context
    )


@pytest.mark.parametrize(
    "selected, message",
    [
        ([1], "1 of 2 requested"),
        ([1, 1], "different clients"),
        ([1, 4], "available"),
        ([1, 2, 3], "at most 2"),
    ],
    ids=["too-few", "repeated", "unknown", "too-many"],
)
def test_the_choice_of_an_override_is_checked(temp_config, selected, message):
    server = _selecting_server(lambda offered: selected)
    with pytest.raises(RuntimeError, match=rf"Server\.choose_clients.*{message}"):
        asyncio.run(server._select_clients())
    server._send_assignment.assert_not_awaited()
    server.client_selection_strategy.on_clients_selected.assert_not_called()


@pytest.mark.parametrize("simulated, minimum", [(False, 1), (True, 2)])
def test_async_selection_can_use_a_smaller_pool(temp_config, simulated, minimum):
    server = _limited_server(1)
    server.asynchronous_mode = True
    server.simulate_wall_time = simulated
    server.minimum_clients = minimum

    asyncio.run(server._select_clients())
    server._send_assignment.assert_awaited_once_with("a", 1)


def test_busy_client_can_supply_the_only_required_async_reply(temp_config):
    server = _limited_server(0)
    server.asynchronous_mode = True
    server._assign_client("b", 2)
    server.training_clients[2] = {"starting_round": 1}
    server.current_round = 1

    asyncio.run(server._select_clients())
    assert server._session_assignments == {"b": 2}
    server._send_assignment.assert_not_awaited()


@pytest.mark.parametrize("simulated", [False, True])
def test_separate_client_can_finish_a_round_without_a_new_selection(
    temp_config, simulated
):
    server = _limited_server(0)
    server.asynchronous_mode = True
    server.simulate_wall_time = simulated
    server.disable_clients = True
    server.current_round = 1
    server._process_clients = AsyncMock()
    reply = (0.0, 2, {})
    if simulated:
        server.reported_clients = [reply]
    else:
        server._assign_client("b", 2)
        server.training_clients[2] = {"starting_round": 1}

    asyncio.run(server._select_clients())
    server._send_assignment.assert_not_awaited()
    if simulated:
        server._process_clients.assert_awaited_once_with(reply)


def test_fedbuff_preserves_uniform_research_weighting(temp_config):
    context = ServerContext()
    context.trainer = SimpleNamespace(zeros=torch.zeros)
    reports = [
        SimpleNamespace(report=SimpleNamespace(num_samples=count)) for count in (2, 6)
    ]
    deltas = [{"w": torch.tensor([value])} for value in (1.0, 5.0)]
    result = asyncio.run(
        FedBuffAggregationStrategy().aggregate_deltas(reports, deltas, context)
    )
    assert result["w"].item() == pytest.approx(3.0)


@pytest.mark.parametrize("delay, mixed", [(1, False), (1, True), (2, True)])
def test_fedbuff_measures_late_updates_from_the_sent_model(temp_config, delay, mixed):
    from plato.serialization.safetensor import deserialize_tree
    from plato.servers import fedavg

    Config().server.synchronous = False
    Config().server.do_test = False
    Config().server.staleness_bound = delay
    Config().trainer.rounds = delay + 1
    server = fedavg.Server(
        model=lambda: torch.nn.Linear(1, 1, bias=False),
        aggregation_strategy=FedBuffAggregationStrategy(),
    )
    server.configure()
    algorithm = server.require_algorithm()
    algorithm.load_weights({"weight": torch.zeros(1, 1)})
    server.clients = {"fast": 1, "slow": 2}
    server.comm_simulation = False
    setattr(server, "sio", SimpleNamespace(emit=AsyncMock()))
    server._send = AsyncMock()

    def report(call, change, samples):
        sid, sent, client_id = call.args
        del server._session_assignments[sid]
        started = server.training_clients.pop(client_id)["starting_round"]
        return SimpleNamespace(
            client_id=client_id,
            staleness=server.current_round - started,
            report=SimpleNamespace(num_samples=samples),
            payload={"weight": deserialize_tree(sent)["weight"] + change},
        )

    asyncio.run(server._select_clients())
    fast, slow = server._send.await_args_list
    for _ in range(delay):
        server.updates = [report(fast, 1, 1)]
        asyncio.run(server._aggregate_reports())
        asyncio.run(server._select_clients())
        fast = server._send.await_args

    server.updates = [report(slow, 2, 1)]
    if mixed:
        server.updates.append(report(fast, 4, 9))
    asyncio.run(server._aggregate_reports())
    # Keep each +1 and add either +2 or the unweighted mean of +2 and +4.
    assert algorithm.extract_weights()["weight"].item() == delay + (3 if mixed else 2)


def _fedasync_algorithm():
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/async/fedasync/fedasync_algorithm.py"
    )
    spec = importlib.util.spec_from_file_location("phase2b_fedasync_algorithm", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Algorithm(trainer=None)


def test_fedasync_keeps_omitted_private_weights(temp_config):
    baseline = {"body": torch.tensor([10.0]), "head": torch.tensor([7.0])}
    update = {"body": torch.tensor([2.0])}
    result = asyncio.run(
        _fedasync_algorithm().aggregate_weights(baseline, [update], mixing=0.25)
    )
    assert result.keys() == baseline.keys()
    assert result["body"].item() == 8.0
    assert torch.equal(result["head"], baseline["head"])
    assert baseline["body"].item() == 10.0


@pytest.mark.parametrize("mixing", [None, 0.75])
def test_fedasync_warns_once_when_the_algorithm_cannot_mix(temp_config, caplog, mixing):
    from plato.servers import fedavg

    Config().server.do_test = False
    if mixing is not None:
        Config().server.mixing_hyperparameter = mixing
    server = fedavg.Server(
        model=lambda: torch.nn.Linear(1, 1),
        aggregation_strategy=FedAsyncAggregationStrategy(),
    )
    with caplog.at_level("WARNING"):
        server.configure()
    warnings = [m for m in caplog.messages if "FedAsync" in m]
    assert len(warnings) == 1
    assert "FedAvg" in warnings[0] and "aggregate_weights" in warnings[0]


def test_fedasync_actual_example_preserves_staleness_mixing(temp_config):
    context = ServerContext()
    context.algorithm = _fedasync_algorithm()
    strategy = FedAsyncAggregationStrategy(
        mixing_hyperparameter=0.9,
        adaptive_mixing=True,
        staleness_func_type="polynomial",
        staleness_func_params={"a": 1},
    )
    updates = [SimpleNamespace(report=SimpleNamespace(num_samples=2), staleness=2)]
    result = asyncio.run(
        strategy.aggregate_weights(
            updates, {"w": torch.tensor([10.0])}, [{"w": torch.tensor([2.0])}], context
        )
    )
    # Staleness 2 reduces mixing to 0.9 / 3, giving 0.7*10 + 0.3*2.
    assert result["w"].item() == pytest.approx(7.6)


@pytest.mark.parametrize("module", ["fedasync_server", "fedasync_server_strategy"])
@pytest.mark.parametrize(
    ("reports", "expected"),
    [
        # One report, on time and one round late: the weight is 0.75 or 0.375.
        ([(2.0, 0)], 4.0),
        ([(2.0, 1)], 7.0),
        # Each report is mixed into the result of the one before: 4, 4.75, 5.5625.
        ([(2.0, 0), (6.0, 1), (8.0, 2)], 5.5625),
    ],
)
def test_fedasync_mixes_in_every_report_of_a_round(
    temp_config, monkeypatch, module, reports, expected, caplog
):
    example = Path(__file__).resolve().parents[2] / "examples/async/fedasync"
    monkeypatch.syspath_prepend(str(example))
    Config().server.update(
        synchronous=False,
        do_test=False,
        mixing_hyperparameter=0.75,
        adaptive_mixing=True,
        # Reports that are 0, 1 and 2 rounds late get the weights 0.75, 0.375 and 0.25.
        staleness_weighting_function=Config.node_from_dict(
            {"type": "polynomial", "a": 1}
        ),
    )
    server = importlib.import_module(module).Server(
        model=lambda: torch.nn.Linear(1, 1, bias=False),
        algorithm=importlib.import_module("fedasync_algorithm").Algorithm,
    )
    server.configure()
    assert not any("FedAsync" in m and "FedAvg" in m for m in caplog.messages)
    server.require_algorithm().load_weights({"weight": torch.tensor([[10.0]])})
    server.updates = [
        SimpleNamespace(
            client_id=client,
            staleness=staleness,
            report=SimpleNamespace(num_samples=1),
            payload={"weight": torch.tensor([[value]])},
        )
        for client, (value, staleness) in enumerate(reports, start=1)
    ]

    asyncio.run(server._aggregate_reports())

    assert server.require_algorithm().extract_weights()["weight"].item() == expected


def test_async_periodic_aggregation_respects_minimum_and_round_order(temp_config):
    from plato.servers import fedavg

    async def scenario():
        server = fedavg.Server()
        server.asynchronous_mode = True
        server.minimum_clients = 2
        events = []

        async def aggregate():
            events.append("aggregate")

        async def wrap():
            events.append("wrap")

        async def select():
            events.append("select")

        setattr(server, "_process_reports", aggregate)
        setattr(server, "wrap_up", wrap)
        setattr(server, "_select_clients", select)
        server.updates = [SimpleNamespace(client_id=1)]
        await server._periodic_task()
        assert events == []
        server.updates.append(SimpleNamespace(client_id=2))
        await server._periodic_task()
        assert events == ["aggregate", "wrap", "select"]

    asyncio.run(scenario())


def test_cross_silo_invalid_hook_output_preserves_trainer_identity(temp_config):
    from plato.servers import fedavg_cs

    server = fedavg_cs.Server()
    server.trainer = SimpleNamespace(client_id=9)

    def set_client_id(client_id):
        assert server.trainer is not None
        server.trainer.client_id = client_id

    server.trainer.set_client_id = set_client_id
    server.updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=1), payload={})
    ]
    setattr(server, "weights_received", lambda weights: [])
    with pytest.raises(ValueError, match="payload"):
        asyncio.run(server._process_reports())
    assert server.trainer.client_id == 9


@pytest.mark.parametrize("edge", [False, True], ids=["central", "edge"])
def test_cross_silo_evaluation_runs_in_worker_before_round_hook(temp_config, edge):
    from plato.servers import fedavg_cs

    Config().algorithm.cross_silo = True
    Config().algorithm.total_silos = 1
    Config().algorithm.local_rounds = 1
    Config().args.id = 3 if edge else None
    Config().args.port = 8001 if edge else None
    Config().server.edge_do_test = edge
    Config().server.do_test = not edge
    server = fedavg_cs.Server()
    server._aggregate_reports = AsyncMock()
    server.callback_handler = Mock()
    caller = threading.get_ident()

    def evaluate(testset, sampler):
        assert threading.get_ident() != caller
        return torch.rand(()).item()

    processed = []

    def record_result():
        processed.append((threading.get_ident(), server.accuracy))

    server.trainer = SimpleNamespace(test=evaluate)
    server.clients_processed = Mock(side_effect=record_result)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        expected = torch.rand(2).tolist()
        torch.manual_seed(7)
        asyncio.run(server._process_reports())
        assert [server.accuracy, torch.rand(()).item()] == expected
    assert processed == [(caller, expected[0])]


@pytest.mark.parametrize("batched", [False, True])
def test_async_partial_round_replaces_only_idle_workers(temp_config, batched):
    from plato.servers import fedavg

    if batched:
        Config().trainer.max_concurrency = 1

    async def scenario():
        server = fedavg.Server()
        server.comm_simulation = False
        server.asynchronous_mode = True
        server.minimum_clients = 1
        server.total_clients = 4
        server.clients_per_round = 3 if batched else 2
        server.clients = {
            "slow": 1,
            "idle": 2,
        }
        server.current_round = 1
        server.selected_clients = [1, 2]
        server.training_clients = {
            1: {
                "id": 1,
                "starting_round": 1,
                "start_time": 0,
                "update_requested": False,
            }
        }
        server._assign_client("slow", 1)
        server.updates = [SimpleNamespace(client_id=2)]
        setattr(server, "sio", SimpleNamespace(emit=AsyncMock()))
        server.algorithm = SimpleNamespace(extract_weights=lambda: {})
        server._send = AsyncMock()
        server._process_reports = AsyncMock()
        server.wrap_up = AsyncMock()
        await server._periodic_task()
        assert server._session_assignments["slow"] == 1
        assert server.training_clients[1]["starting_round"] == 1
        assert 1 not in server.selected_clients
        assert len(server.selected_clients) == server.clients_per_round - 1
        assert list(server._session_assignments) == ["slow", "idle"]
        assert server._send.await_count == 1
        assert server._send.call_args.args[0] == "idle"

    asyncio.run(scenario())


@pytest.mark.parametrize("per_round", [0, 3])
def test_server_refuses_more_clients_per_round_than_there_are(temp_config, per_round):
    from plato.servers import registry

    Config().clients.update(total_clients=2, per_round=per_round)
    message = rf"clients\.per_round \({per_round}\).*clients\.total_clients \(2\)"
    with pytest.raises(ValueError, match=message):
        registry.get()


@pytest.mark.parametrize(
    "server_type, cross_silo",
    [("fedavg_cross_silo", False), ("fedavg", True), (None, True)],
)
def test_builtin_server_must_match_cross_silo(temp_config, server_type, cross_silo):
    from plato.servers import registry

    if server_type:
        temp_config.server.type = server_type
    temp_config.algorithm.update(cross_silo=cross_silo, total_silos=1)
    message = r'server\.type = "fedavg_cross_silo".*algorithm\.cross_silo = true'
    with pytest.raises(ValueError, match=message):
        registry.get()


def test_cross_silo_requires_a_client_for_each_edge_server(temp_config):
    from plato.servers import fedavg_cs, registry

    Config().clients.update(total_clients=6, per_round=2)
    Config().algorithm.update(cross_silo=True, total_silos=3)
    message = r"clients\.per_round \(2\).*algorithm\.total_silos \(3\)"
    server = fedavg_cs.Server()
    with pytest.raises(ValueError, match=message):
        server.configure()

    Config().clients.per_round = 3
    Config().server.do_test = False
    Config().server.type = "fedavg_cross_silo"
    server = registry.get(model=lambda: torch.nn.Linear(1, 1))
    assert isinstance(server, fedavg_cs.Server)
    server.configure()


def test_unknown_server_is_named(temp_config):
    from plato.servers import registry

    Config().server.type = "missing"
    with pytest.raises(ValueError, match="No such server: missing"):
        registry.get()


def test_server_lookup_follows_config_reset(tmp_path, monkeypatch):
    from plato.servers import fedavg, fedavg_he
    from plato.utils import homo_enc

    configs = Path(__file__).resolve().parents[2] / "configs/MNIST"
    monkeypatch.setattr(sys, "argv", ["plato", "--base", str(tmp_path)])
    monkeypatch.setattr(homo_enc, "get_ckks_context", object)
    for suffix, expected in [
        ("", fedavg.Server),
        ("_he", fedavg_he.Server),
        ("", fedavg.Server),
    ]:
        Config.reset()
        monkeypatch.setenv("config_file", str(configs / f"fedavg_lenet5{suffix}.toml"))
        from plato.servers import registry

        assert type(registry.get()) is expected


def test_import_server_needs_no_config(tmp_path):
    env = os.environ.copy()
    env.pop("config_file", None)
    result = subprocess.run(
        [sys.executable, "-c", "import plato.servers.base, plato.servers.registry"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


def test_start_reads_the_port_at_startup(temp_config, monkeypatch):
    from plato.servers import base, fedavg

    server = fedavg.Server()
    Config().server.port = 8123
    run_app = Mock()
    monkeypatch.setattr(base.web, "run_app", run_app)
    server.start()
    assert run_app.call_args.kwargs["port"] == 8123
    server.start(port=0)
    assert run_app.call_args.kwargs["port"] == 0


@pytest.mark.parametrize("target", ["target_accuracy", "target_perplexity"])
def test_unmeasured_value_does_not_meet_a_target(temp_config, target):
    from plato.servers import fedavg

    server = fedavg.Server()
    server.trainer = SimpleNamespace(
        testing_strategy=SimpleNamespace(
            metric=target.removeprefix("target_"),
            higher_is_better=target == "target_accuracy",
        )
    )
    Config().trainer.rounds = 3
    Config().trainer[target] = 0.5
    server.current_round = 1
    server.save_to_checkpoint = Mock()
    server._close = AsyncMock()
    asyncio.run(server.wrap_up())
    server._close.assert_not_awaited()

    # Even a numeric placeholder from a legacy report is not a measurement.
    Config().server.do_test = False
    server.accuracy = 1.0 if target == "target_accuracy" else 0.0
    asyncio.run(server.wrap_up())
    server._close.assert_not_awaited()
    Config().server.do_test = True
    asyncio.run(server.wrap_up())
    server._close.assert_awaited_once()


def test_no_sample_weight_cannot_meet_client_metric_target(temp_config):
    from plato.servers import fedavg
    from plato.trainers.huggingface import HuggingFaceTestingStrategy

    Config().server.do_test = False
    Config().clients.do_test = True
    Config().trainer.rounds = 3
    Config().trainer.target_perplexity = 5
    server = fedavg.Server()
    server.trainer = SimpleNamespace(testing_strategy=HuggingFaceTestingStrategy())
    server.current_round = 1
    server.save_to_checkpoint = Mock()
    server._close = AsyncMock()
    report = SimpleNamespace(num_samples=0, accuracy=float("nan"))
    server.updates = [SimpleNamespace(report=report)]
    server.accuracy, _ = server.get_accuracy_mean_std(server.updates)
    asyncio.run(server.wrap_up())
    server._close.assert_not_awaited()

    report.num_samples = 1
    report.accuracy = 3
    server.accuracy, _ = server.get_accuracy_mean_std(server.updates)
    asyncio.run(server.wrap_up())
    server._close.assert_awaited_once()


def test_central_server_does_not_launch_edges_in_device_mode(temp_config, monkeypatch):
    Config().server.disable_clients = True
    Config().algorithm.cross_silo = True
    Config().algorithm.total_silos = 2
    from plato.servers import base, fedavg

    server = fedavg.Server()
    monkeypatch.setattr(fedavg.Server, "configure", base.Server.configure)
    server.clients_per_round = 2
    server.start = Mock()
    launch = Mock()
    monkeypatch.setattr(base.Server, "_start_clients", launch)
    server.run()
    launch.assert_not_called()
    server.start.assert_called_once_with()


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("resumed", [False, True])
def test_worker_exit_before_registration_fails_the_run(temp_config, resumed, debug):
    from plato.servers import fedavg

    async def scenario():
        Config.general = SimpleNamespace(debug=debug)
        server = fedavg.Server()
        server.current_round = 2 if resumed else 0
        server._workers = [Mock(pid=17, exitcode=19)]
        with pytest.raises(RuntimeError, match="19"):
            await server._periodic_task()

    asyncio.run(scenario())


@pytest.mark.parametrize("completed", [0, 2])
def test_registration_starts_training_once_independent_of_round(temp_config, completed):
    from plato.servers import fedavg

    async def scenario():
        temp_config.server.disable_clients = True
        temp_config.clients.total_clients = 3
        server = fedavg.Server()
        server.current_round = completed
        server.training_will_start = Mock()
        server.callback_handler = Mock()
        # Selection can be waiting for a global round while the local round is 0.
        server._select_clients = AsyncMock()
        await server.register_client("a", 1)
        server.training_will_start.assert_not_called()
        await server.register_client("b", 2)
        await server.register_client("c", 3)
        server.training_will_start.assert_called_once_with()
        server.callback_handler.call_event.assert_called_once_with(
            "on_training_will_start", server
        )
        server._select_clients.assert_awaited_once_with()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "limit, gpus, workers", [(None, 0, 5), (1, 0, 2), (1, 2, 4), (2, 2, 5)]
)
def test_cross_silo_launch_routing_and_registration_agree(
    temp_config, monkeypatch, limit, gpus, workers
):
    from plato.clients import simple
    from plato.servers import base, fedavg_cs

    temp_config.clients.update(total_clients=9, per_round=5)
    temp_config.algorithm.update(cross_silo=True, total_silos=2, local_rounds=1)
    if limit is not None:
        temp_config.trainer.max_concurrency = limit
    monkeypatch.setattr(Config, "gpu_count", staticmethod(lambda: gpus))
    processes = Mock()
    monkeypatch.setattr(base, "mp", processes)

    async def scenario():
        central = fedavg_cs.Server()
        central._select_clients = AsyncMock()
        central._start_clients(as_server=True)
        edges = [call.kwargs["args"][0] for call in processes.Process.call_args_list]
        assert edges == [10, 11]
        processes.reset_mock()
        await central.register_client("left", 10)
        processes.Process.assert_not_called()
        await central.register_client("right", 11)
        central._select_clients.assert_awaited_once_with()
        routes = {edge: [] for edge in edges}
        client = simple.Client()
        for call in processes.Process.call_args_list:
            client.client_id = call.kwargs["args"][0]
            routes[client.get_edge_server_id()].append(client.client_id)
        assert routes == {
            10: list(range(1, (workers + 1) // 2 + 1)),
            11: list(range((workers + 1) // 2 + 1, workers + 1)),
        }
        for edge, ids in routes.items():
            temp_config.args.id = edge
            temp_config.args.port = 8260 + edge
            server = fedavg_cs.Server()
            server._select_clients = AsyncMock()
            assert server.clients_per_round == (3 if edge == 10 else 2)
            for worker in ids:
                server._select_clients.assert_not_awaited()
                await server.register_client(str(worker), worker)
            server._select_clients.assert_awaited_once_with()

    asyncio.run(scenario())


@pytest.mark.parametrize("request_update", [True, False])
def test_saved_epochs_are_deleted_after_the_last_worker_ends(
    temp_config, monkeypatch, request_update
):
    from plato.servers import base, fedavg

    folder = Path(Config().params["model_path"])
    epochs = {
        f"{client}_1_0.5.safetensors{end}" for client in (1, 2) for end in ("", ".pkl")
    }
    kept = {"lenet5.safetensors", "notes.txt"}
    for name in epochs | kept:
        (folder / name).touch()
    present = []

    def join():
        present.append({path.name for path in folder.iterdir()})

    server = fedavg.Server()
    Config().server.request_update = request_update
    monkeypatch.setattr(fedavg.Server, "configure", base.Server.configure)
    server.start = Mock()
    monkeypatch.setattr(server, "_start_clients", lambda: None)
    monkeypatch.setattr(server, "_workers", [SimpleNamespace(join=join)])
    server.run()
    assert present == [epochs | kept]
    left = kept if request_update else epochs | kept
    assert {path.name for path in folder.iterdir()} == left
