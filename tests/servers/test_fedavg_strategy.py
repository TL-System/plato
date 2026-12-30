"""Tests for FedAvg aggregation and algorithm utilities."""

import asyncio
import copy
import csv
import importlib
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from plato.servers.strategies.aggregation import FedAvgAggregationStrategy
from plato.servers.strategies.base import AggregationStrategy, ServerContext
from plato.trainers.composable import ComposableTrainer


def _mock_evaluation_state():
    from plato.evaluators.runner import (
        EVALUATION_PRIMARY_KEY,
        EVALUATION_RESULTS_KEY,
    )

    payload = {
        "evaluator": "mock",
        "primary_metric": "mock_score",
        "metrics": {"mock_score": 0.8, "aux_metric": 0.2},
        "higher_is_better": {"mock_score": True, "aux_metric": False},
        "metadata": {"source": "unit-test"},
        "artifacts": {"report": "mock.json"},
        "primary_value": 0.8,
    }

    return {
        EVALUATION_PRIMARY_KEY: {
            "evaluator": "mock",
            "metric": "mock_score",
            "value": 0.8,
        },
        EVALUATION_RESULTS_KEY: {"mock": payload},
    }


def _mock_lighteval_state():
    from plato.evaluators.runner import (
        EVALUATION_PRIMARY_KEY,
        EVALUATION_RESULTS_KEY,
    )

    payload = {
        "evaluator": "lighteval",
        "primary_metric": "ifeval_avg",
        "metrics": {
            "ifeval_avg": 0.21875,
            "hellaswag": 0.0,
            "arc_avg": 0.28125,
            "arc_easy": 0.375,
            "arc_challenge": 0.1875,
            "piqa": 0.0,
        },
        "higher_is_better": {},
        "metadata": {
            "raw_metrics": {
                "all": {
                    "acc": 0.28125,
                    "prompt_level_strict_acc": 0.21875,
                },
                "arc:challenge:0": {
                    "acc": 0.1875,
                    "acc_stderr": 0.0701,
                },
                "arc:easy:0": {
                    "acc": 0.375,
                    "acc_stderr": 0.0869,
                },
                "ifeval:0": {
                    "inst_level_loose_acc": 0.3191489361702128,
                    "prompt_level_loose_acc": 0.21875,
                    "prompt_level_strict_acc": 0.21875,
                },
                "hellaswag:0": {
                    "em": 0.0,
                    "em_stderr": 0.0,
                },
                "piqa_hf:0": {
                    "em": 0.0,
                    "em_stderr": 0.0,
                },
            }
        },
        "artifacts": {},
        "primary_value": 0.21875,
    }

    return {
        EVALUATION_PRIMARY_KEY: {
            "evaluator": "lighteval",
            "metric": "ifeval_avg",
            "value": 0.21875,
        },
        EVALUATION_RESULTS_KEY: {"lighteval": payload},
    }


def _runtime_update():
    return SimpleNamespace(
        report=SimpleNamespace(
            num_samples=4,
            accuracy=0.5,
            processing_time=0.1,
            comm_time=0.2,
            training_time=0.3,
        )
    )


def test_fedavg_aggregation_weighted_mean(temp_config):
    """FedAvg aggregation should compute the weighted mean of client deltas."""
    trainer = ComposableTrainer(model=lambda: torch.nn.Linear(2, 1))
    trainer.set_client_id(0)

    context = ServerContext()
    context.trainer = trainer

    deltas = [
        {"weight": torch.ones((1, 2)), "bias": torch.tensor([0.5])},
        {"weight": torch.full((1, 2), 3.0), "bias": torch.tensor([1.5])},
    ]
    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=10)),
        SimpleNamespace(report=SimpleNamespace(num_samples=30)),
    ]

    aggregated = asyncio.run(
        FedAvgAggregationStrategy().aggregate_deltas(updates, deltas, context)
    )

    expected_weight = deltas[0]["weight"] * 0.25 + deltas[1]["weight"] * 0.75
    expected_bias = deltas[0]["bias"] * 0.25 + deltas[1]["bias"] * 0.75

    assert torch.allclose(aggregated["weight"], expected_weight)
    assert torch.allclose(aggregated["bias"], expected_bias)


def _average_many(dtype, baseline_dtype=None):
    """Average 100 unequal clients, as weights if a baseline dtype is given."""
    generator = torch.Generator().manual_seed(7)
    values = 1 + 0.1 * torch.randn(100, 64, generator=generator)
    payloads = [{"weight": value.to(dtype)} for value in values]
    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=count))
        for count in range(1, 101)
    ]
    strategy, context = FedAvgAggregationStrategy(), ServerContext()
    if baseline_dtype is None:
        run = strategy.aggregate_deltas(updates, payloads, context)
    else:
        baseline = {"weight": torch.zeros(64, dtype=baseline_dtype)}
        run = strategy.aggregate_weights(updates, baseline, payloads, context)
    result = asyncio.run(run)
    assert result is not None
    # The plain sum, at the precision of the payload but at least 32 bits.
    wide = torch.promote_types(dtype, torch.float32)
    expected = torch.zeros(64, dtype=wide)
    for payload, count in zip(payloads, range(1, 101), strict=True):
        expected = expected + payload["weight"].to(wide) * (count / 5050)
    return result["weight"], expected


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_many_half_precision_updates_average_in_float32(dtype):
    for baseline_dtype in (torch.float32, dtype, None):
        average, expected = _average_many(dtype, baseline_dtype)
        # Deltas have no model to follow, so they keep the dtype they came in.
        assert average.dtype == (baseline_dtype or dtype)
        assert torch.equal(average, expected.to(average.dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_full_precision_updates_average_bit_for_bit_as_a_plain_sum(dtype):
    for baseline_dtype in (dtype, None):
        average, expected = _average_many(dtype, baseline_dtype)
        assert average.dtype == dtype
        assert torch.equal(average, expected)


def test_fedavg_aggregation_skips_feature_payloads(temp_config):
    """Feature updates should be ignored by the FedAvg aggregator."""
    trainer = ComposableTrainer(model=lambda: torch.nn.Linear(2, 1))
    trainer.set_client_id(0)

    context = ServerContext()
    context.trainer = trainer

    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=10, type="features")),
    ]

    model = trainer.model
    assert model is not None
    aggregated = asyncio.run(
        FedAvgAggregationStrategy().aggregate_weights(
            updates, model.state_dict(), [{}], context
        )
    )

    assert aggregated is None


class DummyAlgorithm:
    """Minimal algorithm stub for server aggregation dispatch tests."""

    def __init__(self, baseline):
        self.current = {name: tensor.clone() for name, tensor in baseline.items()}

    def extract_weights(self):
        return {name: tensor.clone() for name, tensor in self.current.items()}

    def compute_weight_deltas(self, baseline_weights, weights_list):
        return [
            {
                name: weights[name] - baseline_weights[name]
                for name in baseline_weights.keys()
            }
            for weights in weights_list
        ]

    def update_weights(self, deltas):
        self.current = {
            name: self.current[name] + deltas[name] for name in self.current.keys()
        }
        return self.extract_weights()

    def load_weights(self, weights):
        self.current = {name: tensor.clone() for name, tensor in weights.items()}


class DeltaOnlyStrategy(FedAvgAggregationStrategy):
    """Strategy overriding only delta aggregation to exercise dispatch."""

    def __init__(self):
        super().__init__()
        self.delta_calls = 0

    async def aggregate_deltas(self, updates, deltas_received, context):
        self.delta_calls += 1
        return await super().aggregate_deltas(updates, deltas_received, context)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("bad_count", [-1, float("nan"), float("inf"), -float("inf")])
def test_aggregation_rejects_invalid_weights(temp_config, direct, reverse, bad_count):
    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=bad_count)),
        SimpleNamespace(report=SimpleNamespace(num_samples=2)),
    ]
    payloads = [{"weight": torch.tensor([1.0])}, {"weight": torch.tensor([4.0])}]
    if reverse:
        updates.reverse()
        payloads.reverse()
    strategy = FedAvgAggregationStrategy()
    context = ServerContext()
    operation = (
        strategy.aggregate_weights(updates, payloads[0], payloads, context)
        if direct
        else strategy.aggregate_deltas(updates, payloads, context)
    )
    with pytest.raises(ValueError, match="sample"):
        asyncio.run(operation)
    assert all(torch.isfinite(p["weight"]).all() for p in payloads)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("payload_count", [0, 2])
def test_aggregation_rejects_cardinality_mismatch(temp_config, direct, payload_count):
    updates = [SimpleNamespace(report=SimpleNamespace(num_samples=1))]
    payloads = [{"weight": torch.tensor([1.0])} for _ in range(payload_count)]
    strategy = FedAvgAggregationStrategy()
    context = ServerContext()
    operation = (
        strategy.aggregate_weights(updates, {}, payloads, context)
        if direct
        else strategy.aggregate_deltas(updates, payloads, context)
    )
    with pytest.raises(ValueError, match="payload"):
        asyncio.run(operation)


def test_client_supplied_deltas_are_added_to_the_baseline(temp_config, monkeypatch):
    from plato.config import Config

    directory = Path(__file__).resolve().parents[2] / "examples/model_pruning/fedscr"
    monkeypatch.syspath_prepend(str(directory))
    module = importlib.import_module("fedscr_server")
    Config().server.do_test = False
    server = module.Server(model=lambda: torch.nn.Linear(1, 1, bias=False))
    server.configure()
    server.trainer.use_adaptive = False
    server.algorithm.load_weights({"weight": torch.tensor([[10.0]])})
    server.updates = [
        SimpleNamespace(
            client_id=i,
            report=SimpleNamespace(
                num_samples=count,
                accuracy=0,
                processing_time=0,
                comm_time=0,
                training_time=0,
            ),
            payload={"weight": torch.tensor([[delta]])},
        )
        for i, count, delta in [(1, 1, 1.0), (2, 3, 5.0)]
    ]
    asyncio.run(server._process_reports())
    assert server.algorithm.extract_weights()["weight"].item() == 14.0
    assert server.total_samples == 4


def _dispatch_server(kind):
    from plato.servers import fedavg

    class DirectStrategy(DeltaOnlyStrategy):
        async def aggregate_weights(
            self, updates, baseline_weights, weights_received, context
        ):
            context.state["direct"] = True
            return await super().aggregate_weights(
                updates, baseline_weights, weights_received, context
            )

    strategies = {
        "ordinary": None,
        "delta": DeltaOnlyStrategy(),
        "direct": DirectStrategy(),
    }
    server = fedavg.Server(aggregation_strategy=strategies[kind])
    server.algorithm = DummyAlgorithm({"weight": torch.tensor([10.0])})
    server.context.algorithm = server.algorithm
    server.context.server = server
    setattr(server, "clients_processed", lambda: None)
    server.updates = [
        SimpleNamespace(
            client_id=index,
            report=SimpleNamespace(
                num_samples=count,
                accuracy=accuracy,
                processing_time=0,
                training_time=0,
                comm_time=0,
            ),
            payload={"weight": torch.tensor([value])},
        )
        for index, count, accuracy, value in [(1, 0.25, 0.2, 1.0), (2, 0.75, 0.8, 4.0)]
    ]
    return server


def test_server_rejects_an_empty_aggregation_strategy_at_construction(temp_config):
    from plato.servers import fedavg

    class Empty(AggregationStrategy):
        pass

    strategy = Empty()
    with pytest.raises(TypeError, match="Empty.*aggregate_weights.*aggregate_deltas"):
        fedavg.Server(aggregation_strategy=strategy)


def test_weights_only_strategy_needs_no_delta_hook(temp_config):
    from plato.servers import fedavg

    class First(AggregationStrategy):
        async def aggregate_weights(
            self, updates, baseline_weights, weights_received, context
        ):
            return weights_received[0]

    server = fedavg.Server(aggregation_strategy=First())
    server.algorithm = DummyAlgorithm({"weight": torch.tensor([10.0])})
    server.updates = _dispatch_server("ordinary").updates
    asyncio.run(server._aggregate_reports())
    assert server.algorithm.current["weight"].item() == 1.0


@pytest.mark.parametrize(
    "change",
    ["weights", "updates", "reports", "ids", "report_id", "payloads", "originals"],
)
def test_hooks_cannot_reassign_payloads_to_other_clients(temp_config, change):
    server = _dispatch_server("direct")
    transformed = []

    def receive(weights):
        if change == "weights":
            return weights[::-1]
        transformed.extend(copy.deepcopy(weights))
        return transformed

    def select(updates, context):
        first, last = updates
        if change == "updates":
            updates.reverse()
        if change == "reports":
            first.report, last.report = last.report, first.report
        if change == "ids":
            first.client_id, last.client_id = last.client_id, first.client_id
        if change == "report_id":
            first.report.client_id = last.client_id
        if change == "payloads":
            first.payload, last.payload = last.payload, first.payload
        if change == "originals":
            transformed[:] = [last.payload, first.payload]

    server.weights_received = receive
    server.client_selection_strategy.on_reports_received = select
    with pytest.raises(ValueError, match="reordered|association"):
        asyncio.run(server._aggregate_reports())
    assert "direct" not in server.context.state
    assert server.algorithm.current["weight"].item() == 10.0


@pytest.mark.parametrize("filtered", [0, 1, 2])
def test_filter_pairs_then_copy_them_in_the_selector(temp_config, filtered):
    server = _dispatch_server("ordinary")

    def receive(weights):
        server.updates = server.updates[filtered:]
        return weights[filtered:]

    def select(updates, context):
        updates[:] = copy.deepcopy(updates)

    server.weights_received = receive
    server.client_selection_strategy.on_reports_received = select
    asyncio.run(server._aggregate_reports())
    assert server.algorithm.current["weight"].item() == (3.25, 4.0, 10.0)[filtered]


@pytest.mark.parametrize("samples", [[], [(0, 0.5)], [(2, float("nan"))], [(1, None)]])
def test_no_measured_client_accuracy_is_nan(temp_config, samples):
    from plato.servers import fedavg

    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=n, accuracy=accuracy))
        for n, accuracy in samples
    ]
    mean, std = fedavg.Server.get_accuracy_mean_std(updates)
    assert math.isnan(mean) and math.isnan(std)


def test_empty_partition_cannot_poison_the_round_with_nan(temp_config):
    temp_config.server.do_test = False
    temp_config.clients.do_test = True
    server = _dispatch_server("ordinary")
    empty, other = server.updates
    empty.report.num_samples = 0
    empty.report.train_loss = empty.report.accuracy = float("nan")
    empty.payload["weight"].fill_(float("nan"))
    other.report.num_samples = 4
    other.report.train_loss = 1.25

    asyncio.run(server._process_reports())

    assert server.algorithm.current["weight"].item() == 4.0
    logged = server.get_logged_items()
    assert logged["accuracy"] == pytest.approx(0.8)
    assert logged["accuracy_std"] == 0
    assert logged["train_loss"] == 1.25


def test_accuracy_weights_only_measured_clients_including_zero(temp_config):
    server = _dispatch_server("ordinary")
    server.updates[0].report.accuracy = 0.0
    skipped = _runtime_update()
    skipped.report.accuracy = float("nan")
    server.updates.append(skipped)
    assert server.get_accuracy_mean_std(server.updates) == pytest.approx(
        (0.6, math.sqrt(0.12))
    )


@pytest.mark.parametrize(
    "edge, rounds, expected",
    [(False, 3, (0.8, 0.0)), (True, 1, (0.8, 0.0)), (False, 2, (0.4, 0.4))],
)
def test_client_test_interval_uses_the_training_round(
    temp_config, edge, rounds, expected
):
    """Only the personalization round, after trainer.rounds, is always tested."""
    from plato.config import Config
    from plato.servers import fedavg, fedavg_cs

    Config().server.do_test = False
    Config().clients.do_test = True
    Config().clients.test_interval = 2
    Config().trainer.rounds = rounds
    if edge:
        Config().algorithm.cross_silo = True
        Config().algorithm.total_silos = 1
        Config().args.port = 8001
        Config().args.id = 3
    server = fedavg_cs.Server() if edge else fedavg.Server()
    server.current_round = 3
    server.updates = [
        SimpleNamespace(
            staleness=age, report=SimpleNamespace(num_samples=1, accuracy=score)
        )
        for age, score in [(0, 0), (1, 0.8)]
    ]
    asyncio.run(server._evaluate_model())
    assert (server.accuracy, server.accuracy_std) == pytest.approx(expected)


@pytest.mark.parametrize("edge_test", [False, True])
def test_central_accuracy_ignores_unmeasured_silos(temp_config, edge_test):
    from plato.config import Config
    from plato.servers import fedavg_cs

    Config().algorithm.cross_silo = True
    Config().algorithm.total_silos = 2
    Config().algorithm.local_rounds = 1
    Config().server.do_test = False
    Config().server.edge_do_test = edge_test
    Config().clients.do_test = not edge_test
    server = fedavg_cs.Server()
    server.updates = [_runtime_update(), _runtime_update()]
    for update, score in zip(server.updates, [0.8, math.nan], strict=True):
        update.report.accuracy = score
        update.report.average_accuracy = math.nan if edge_test else score
    asyncio.run(server._evaluate_model())
    assert (server.accuracy, server.accuracy_std) == (0.8, 0.0)
    server.updates = []
    asyncio.run(server._evaluate_model())
    logged = server.get_logged_items()
    assert math.isnan(logged["accuracy"]) and math.isnan(logged["accuracy_std"])


@pytest.mark.parametrize(
    "target, filtered", [("target_accuracy", True), ("target_perplexity", False)]
)
def test_unmeasured_round_logs_nan_and_reaches_round_limit(
    temp_config, monkeypatch, caplog, target, filtered
):
    from plato.config import Config

    Config().server.do_test = False
    Config().clients.do_test = False
    Config().params["result_types"] = "round, accuracy, accuracy_std"
    Config().trainer.rounds = 2
    setattr(Config().trainer, target, 0.5)
    server = _dispatch_server("ordinary")
    if target == "target_perplexity":
        from plato.trainers.huggingface import HuggingFaceTestingStrategy

        server.trainer = SimpleNamespace(testing_strategy=HuggingFaceTestingStrategy())
    server.current_round = 1
    for update in server.updates:
        update.report.accuracy = 0
    if filtered:
        server.updates = []
    monkeypatch.setattr(server, "save_to_checkpoint", lambda: None)
    close = AsyncMock()
    monkeypatch.setattr(server, "_close", close)

    with caplog.at_level("INFO"):
        asyncio.run(server._process_reports())
    score = "accuracy: nan%" if target == "target_accuracy" else "perplexity: nan"
    assert f"Average client {score}." in caplog.text
    results = next(Path(Config().params["result_path"]).glob("*.csv"))
    with results.open() as stream:
        row = next(csv.DictReader(stream))
    assert row["accuracy"] == row["accuracy_std"] == "nan"
    asyncio.run(server.wrap_up())
    close.assert_not_awaited()
    server.current_round += 1
    asyncio.run(server.wrap_up())
    close.assert_awaited_once()


def test_detector_median_receives_absolute_weights(temp_config, monkeypatch):
    from plato.config import Config

    directory = Path(__file__).resolve().parents[2] / "examples/detector"
    monkeypatch.syspath_prepend(str(directory))
    from aggregations import MedianAggregationStrategy

    Config().server.do_test = False
    server = _dispatch_server("ordinary")
    server.aggregation_strategy = MedianAggregationStrategy()
    asyncio.run(server._process_reports())
    assert server.algorithm.current["weight"].item() == 1.0


@pytest.mark.parametrize("kind", ["ordinary", "direct", "delta"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "defect", ["negative", "nonfinite", "hook_extra", "hook_missing"]
)
def test_server_validates_raw_and_hook_inputs_before_any_dispatch(
    temp_config, kind, reverse, defect
):
    from plato.config import Config

    Config().server.do_test = False
    server = _dispatch_server(kind)
    if defect == "negative":
        server.updates[0].report.num_samples = -1
    elif defect == "nonfinite":
        server.updates[0].report.num_samples = float("nan")
    else:
        server.weights_received = (
            (lambda weights: weights + [weights[0]])
            if defect == "hook_extra"
            else (lambda weights: weights[:1])
        )
    if reverse:
        server.updates.reverse()
    before = server.algorithm.extract_weights()
    selection_state = dict(server.context.state)
    with pytest.raises(ValueError, match="sample|payload"):
        asyncio.run(server._process_reports())
    assert torch.equal(server.algorithm.current["weight"], before["weight"])
    assert server.context.state == selection_state
    assert "direct" not in server.context.state
    if isinstance(server.aggregation_strategy, DeltaOnlyStrategy):
        assert server.aggregation_strategy.delta_calls == 0


@pytest.mark.parametrize("kind", ["ordinary", "direct", "delta"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("zero", ["none", "one", "all"])
def test_server_preserves_fractional_and_zero_sample_dispatch(
    temp_config, kind, reverse, zero
):
    from plato.config import Config

    Config().server.do_test = False
    server = _dispatch_server(kind)
    if zero != "none":
        server.updates[0].report.num_samples = 0
    if zero == "all":
        server.updates[1].report.num_samples = 0
    if reverse:
        server.updates.reverse()
    if zero == "all":
        with pytest.raises(ValueError, match="positive.*sample|sample.*positive"):
            asyncio.run(server._process_reports())
        assert server.algorithm.current["weight"].item() == 10.0
        return
    asyncio.run(server._process_reports())
    expected = {"none": 3.25, "one": 4.0}[zero]
    assert server.algorithm.current["weight"].item() == pytest.approx(expected)
    if kind == "direct":
        assert server.context.state["direct"]
        assert server.aggregation_strategy.delta_calls == 0
    if kind == "delta":
        assert server.aggregation_strategy.delta_calls == 1


@pytest.mark.parametrize("direct", [False, True])
def test_zero_samples_cannot_be_hidden_by_feature_reports(temp_config, direct):
    strategy = FedAvgAggregationStrategy()
    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=7, type="features")),
        SimpleNamespace(report=SimpleNamespace(num_samples=0)),
    ]
    payloads = [{}, {"weight": torch.ones(1)}]
    context = ServerContext()
    with pytest.raises(ValueError, match="positive.*sample|sample.*positive"):
        asyncio.run(
            strategy.aggregate_weights(updates, {}, payloads, context)
            if direct
            else strategy.aggregate_deltas(updates, payloads, context)
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_feature_samples_do_not_dilute_fractional_weight_reference(
    temp_config, reverse
):
    updates = [
        SimpleNamespace(report=SimpleNamespace(num_samples=100, type="features")),
        SimpleNamespace(report=SimpleNamespace(num_samples=0.25)),
        SimpleNamespace(report=SimpleNamespace(num_samples=0.75)),
        SimpleNamespace(report=SimpleNamespace(num_samples=0)),
    ]
    payloads = [{}, {"w": torch.tensor([1.0])}, {"w": torch.tensor([4.0])}, {}]
    if reverse:
        updates.reverse()
        payloads.reverse()
    result = asyncio.run(
        FedAvgAggregationStrategy().aggregate_weights(
            updates, {"w": torch.tensor([0.0])}, payloads, ServerContext()
        )
    )
    assert result is not None
    assert result["w"].item() == pytest.approx(3.25)


def test_fedavg_server_prefers_custom_delta_strategy_over_inherited_weights(
    temp_config,
):
    """Custom delta strategies should not be bypassed by inherited weight hooks."""
    from plato.config import Config
    from plato.servers import fedavg

    Config().server.do_test = False

    strategy = DeltaOnlyStrategy()
    server = fedavg.Server(aggregation_strategy=strategy)

    baseline = {"weight": torch.zeros((1, 2)), "bias": torch.zeros(1)}
    server.algorithm = DummyAlgorithm(baseline)
    server.context.algorithm = server.algorithm
    server.context.server = server

    server.updates = [
        SimpleNamespace(
            client_id=1,
            report=SimpleNamespace(
                num_samples=1,
                accuracy=0.5,
                processing_time=0.1,
                comm_time=0.1,
                training_time=0.1,
            ),
            payload={
                "weight": torch.ones((1, 2)),
                "bias": torch.ones(1),
            },
        )
    ]

    asyncio.run(server._process_reports())

    assert strategy.delta_calls == 1
    assert torch.allclose(server.algorithm.current["weight"], torch.ones((1, 2)))
    assert torch.allclose(server.algorithm.current["bias"], torch.ones(1))


def test_csv_omits_missing_losses_from_the_weighted_average(temp_config):
    from plato.config import Config
    from plato.servers import fedavg

    Config.params["result_types"] = "round, train_loss"
    server = fedavg.Server()
    server.current_round = 1
    server.updates = [_runtime_update()]
    server.callback_handler.call_event("on_clients_processed", server)

    first, second = _runtime_update(), _runtime_update()
    first.report.train_loss = 2.0
    second.report.train_loss = 6.0
    second.report.num_samples = 12
    server.current_round = 2
    server.updates.extend([first, second])
    server.callback_handler.call_event("on_clients_processed", server)
    server.updates.reverse()
    assert server.get_logged_items()["train_loss"] == 5.0

    result = next(Path(Config.params["result_path"]).glob("*.csv"))
    with result.open(newline="") as rows:
        assert list(csv.reader(rows)) == [
            ["round", "train_loss"],
            ["1", ""],
            ["2", "5.0"],
        ]


def test_fedavg_server_logged_items_flatten_evaluator_metrics(
    temp_config, tmp_path
):
    """FedAvg should keep accuracy while surfacing evaluator summary metrics."""
    from plato.config import Config
    from plato.servers import fedavg

    result_path = tmp_path / "results"
    result_path.mkdir()
    Config.params["result_path"] = str(result_path)

    server = fedavg.Server()
    server.current_round = 2
    server.accuracy = 0.5
    server.accuracy_std = 0.0
    server.initial_wall_time = 10.0
    server.wall_time = 15.0
    server.comm_overhead = 1.5
    server.updates = [_runtime_update()]
    server.trainer = SimpleNamespace(
        context=SimpleNamespace(state=_mock_evaluation_state())
    )

    logged_items = server.get_logged_items()

    assert logged_items["accuracy"] == 0.5
    assert logged_items["evaluation_primary_value"] == 0.8
    assert logged_items["evaluation_mock_score"] == 0.8
    assert logged_items["evaluation_aux_metric"] == 0.2


def test_fedavg_server_logged_items_include_detailed_lighteval_metrics(
    temp_config, tmp_path
):
    """FedAvg should expose detailed Lighteval task metrics for CSV logging."""
    from plato.config import Config
    from plato.servers import fedavg

    result_path = tmp_path / "results"
    result_path.mkdir()
    Config.params["result_path"] = str(result_path)

    server = fedavg.Server()
    server.current_round = 2
    server.accuracy = 0.5
    server.accuracy_std = 0.0
    server.initial_wall_time = 10.0
    server.wall_time = 15.0
    server.comm_overhead = 1.5
    server.updates = [_runtime_update()]
    server.trainer = SimpleNamespace(
        context=SimpleNamespace(state=_mock_lighteval_state())
    )

    logged_items = server.get_logged_items()

    assert logged_items["evaluation_ifeval_avg"] == 0.21875
    assert logged_items["evaluation_arc_easy"] == 0.375
    assert logged_items["evaluation_arc_challenge"] == 0.1875
    assert logged_items["evaluation_ifeval_prompt_level_strict_acc"] == 0.21875
    assert logged_items["evaluation_ifeval_inst_level_loose_acc"] == 0.3191489361702128
    assert logged_items["evaluation_hellaswag_em"] == 0.0
    assert logged_items["evaluation_piqa_em"] == 0.0
    assert logged_items["evaluation_arc_easy_acc"] == 0.375
    assert logged_items["evaluation_arc_challenge_acc_stderr"] == 0.0701


def test_fedavg_server_does_not_persist_evaluator_jsonl_sidecar(
    temp_config, tmp_path
):
    """FedAvg should rely on CSV logging instead of a JSONL sidecar."""
    from plato.config import Config
    from plato.servers import fedavg

    result_path = tmp_path / "results"
    result_path.mkdir()
    Config.params["result_path"] = str(result_path)

    server = fedavg.Server()
    server.current_round = 3
    server.accuracy = 0.5
    server.trainer = SimpleNamespace(
        context=SimpleNamespace(state=_mock_evaluation_state())
    )

    server.clients_processed()

    assert not any(result_path.glob("*_evaluation.jsonl"))
