"""The detector example's history between rounds belongs to one run."""

import asyncio
import importlib
import itertools
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.integration.utils import build_minimal_config, configure_environment

DETECTOR = Path(__file__).resolve().parents[2] / "examples/detector"
BASELINE = {"weight": torch.zeros(2)}


def afa(root, rounds=itertools.count(1), current_round=None):
    updates = [SimpleNamespace(client_id=1), SimpleNamespace(client_id=2)]
    weights = [
        {"weight": torch.tensor([1.0, 0.0])},
        {"weight": torch.tensor([0.0, 1.0])},
    ]
    strategy = importlib.import_module("aggregations").AfaAggregationStrategy()
    context = SimpleNamespace(current_round=current_round or next(rounds))
    aggregated = strategy.aggregate_weights(updates, BASELINE, weights, context)
    return asyncio.run(aggregated)["weight"].tolist()


def smoothing(root, values=itertools.count(1)):
    # Growing values show whether the previous one was mixed in.
    value = torch.tensor([float(next(values))])
    module = importlib.import_module("attacks")
    return (module.smoothing("benign", value) - value).tolist()


def detector(name):
    def run(root):
        module = importlib.import_module("detectors")
        weights = [{"weight": torch.tensor([1.0, 0.0])}, {"weight": torch.ones(2)}]
        getattr(module, name)(BASELINE, weights, weights, [1, 2], [0, 0])
        newest = max(root.rglob("*.pkl"), key=lambda path: path.stat().st_mtime_ns)
        with newest.open("rb") as file:
            return len(pickle.load(file))

    return run


@pytest.fixture
def run(tmp_path, monkeypatch):
    clusters = SimpleNamespace(AgglomerativeClustering=None, KMeans=None)
    monkeypatch.setitem(sys.modules, "sklearn", SimpleNamespace(cluster=clusters))
    monkeypatch.setitem(sys.modules, "sklearn.cluster", clusters)
    monkeypatch.syspath_prepend(str(DETECTOR))
    # In a container, every server has the same process ID.
    monkeypatch.setattr(os, "getpid", lambda: 1)
    monkeypatch.chdir(tmp_path)
    config = build_minimal_config()
    config["clients"].update(total_clients=4, per_round=4, attacker_ids="1")
    config["server"].update(staleness_bound=20, detector_type="FLDetector")
    config["algorithm"].update(low_momentum=0.5)

    def start_process():
        monkeypatch.delitem(sys.modules, "detectors", raising=False)
        monkeypatch.delitem(sys.modules, "detector_server", raising=False)

    def run(session, use_history, new_process=False, **arguments):
        if new_process:
            start_process()
        with configure_environment(config, runtime_root=tmp_path) as current:
            current.params["session_id"] = session
            Path(current.params["checkpoint_path"]).mkdir(parents=True, exist_ok=True)
            return use_history(tmp_path, **arguments)

    start_process()
    return run


@pytest.mark.parametrize(
    "use_history",
    [afa, smoothing, detector("async_filter")],
    ids=["afa", "attack", "async_filter"],
)
def test_a_new_run_never_continues_from_saved_history(run, use_history):
    first = run("first", use_history)
    assert run("first", use_history) != first
    # A resumed server is a new process with the same session ID.
    assert run("first", use_history, new_process=True) != first
    assert run("second", use_history) == first


def test_afa_counts_a_repeated_round_once(run):
    expected = [run("whole", afa, current_round=number) for number in (1, 2, 3)]
    assert len({str(result) for result in expected}) == 3
    # The server stops after it aggregates round 2, but before its checkpoint.
    interrupted = [run("stopped", afa, current_round=number) for number in (1, 2)]
    interrupted.pop()
    interrupted += [run("stopped", afa, current_round=number) for number in (2, 3)]
    assert interrupted == expected


def fl_round(number, offsets):
    """Return approved client IDs in arrival order, which changes every round."""
    server = importlib.import_module("detector_server").Server
    order = [3, 1, 4, 2] if number % 2 else [2, 4, 1, 3]
    # Model steps alternate between +1 and -1 on the first axis. The
    # Hessian term predicts this change regardless of the client offsets.
    x = float(number % 2)
    baseline = {"weight": torch.tensor([x, 0.0])}
    weights = [
        {"weight": torch.tensor([1 - x, 10 * i + offsets[i - 1]])} for i in order
    ]
    algorithm = SimpleNamespace(
        extract_weights=lambda: baseline,
        compute_weight_deltas=lambda base, received: [
            {"weight": w["weight"] - base["weight"]} for w in received
        ],
    )
    instance = SimpleNamespace(
        updates=[SimpleNamespace(client_id=i, staleness=0) for i in order],
        current_round=number,
        blacklist=[],
        _require_algorithm=lambda: algorithm,
    )
    approved = server.weights_filter(instance, weights)
    kept = [update.client_id for update in instance.updates]
    torch.testing.assert_close(approved, [weights[order.index(i)] for i in kept])
    return kept


def test_fl_detector_uses_each_clients_last_ten_errors_once(run, monkeypatch):
    scores = []
    pairs = []

    def rounds(root, numbers):
        module = importlib.import_module("detectors")
        project = module.lbfgs

        def record(*args):
            pairs.append(len(args[0]) - 1)
            return project(*args)

        monkeypatch.setattr(module, "lbfgs", record)
        monkeypatch.setattr(module, "gap_statistics", lambda s: scores.append(s))
        monkeypatch.setattr(module, "detection", lambda s: pytest.fail("no attack"))
        for number in numbers:
            # Only client 1 changes in round 3. After that all change equally.
            offsets = [max(number - 3, 0)] * 4
            offsets[0] += int(number >= 3)
            assert len(fl_round(number, offsets)) == 4

    run("first", rounds, numbers=range(1, 9))
    # The server stopped after filtering round 8 but before its checkpoint.
    run("first", rounds, new_process=True, numbers=range(8, 14))
    assert pairs[-2:] == [10, 10]
    assert len(scores) == 2
    np.testing.assert_allclose(scores[0], [0.325, 0.225, 0.225, 0.225], atol=1e-6)
    np.testing.assert_allclose(scores[1], [0.25] * 4)
    run("second", rounds, numbers=[1])
    assert len(scores) == 2


def test_fl_detector_removes_the_high_score_in_arrival_order(run, monkeypatch):
    def rounds(root):
        module = importlib.import_module("detectors")
        monkeypatch.setattr(module, "gap_statistics", lambda s: True)
        monkeypatch.setattr(
            module, "detection", lambda s: (np.flatnonzero(s > 0.5), [])
        )
        for number in range(1, 14):
            kept = fl_round(number, [0, number, 0, 0])
            if number < 12:
                assert len(kept) == 4
        assert kept == [3, 1, 4]

    run("first", rounds)


def test_fl_detector_projects_the_global_step_with_ten_secant_pairs(run):
    def project(root):
        module = importlib.import_module("detectors")
        # The first nine corrections affect only x. The last pair is
        # s=(1, 0), y=(2, 1), so sigma=2 and H=[[2, 1], [1, 2.5]].
        steps = [torch.tensor([2.0 - i % 2, 0.0]) for i in range(10)]
        steps.append(torch.tensor([3.0, 1.0]))
        result = module.lbfgs(steps)
        torch.testing.assert_close(result, torch.tensor([7.0, 5.5]))
        torch.testing.assert_close(module.lbfgs([steps[0]] * 2), torch.zeros(2))

    run("first", project)


def test_gap_statistics_accepts_a_single_group(run):
    def check(root):
        gap = importlib.import_module("detectors").gap_statistics
        assert not gap(np.ones(4))
        assert not gap(np.array([0.1, 0.2]))

    run("first", check)


@pytest.mark.parametrize("staleness", [19, 20, 21])
def test_async_filter_accepts_updates_at_the_staleness_bound(run, staleness):
    # The server waits only for clients that are already past the bound of 20.
    weights = [{"weight": torch.ones(2)}, {"weight": torch.zeros(2)}]
    arguments = (BASELINE, weights, weights, [1, 2], [0, staleness])

    def use_history(root):
        return importlib.import_module("detectors").async_filter(*arguments)

    malicious, approved = run("first", use_history)
    assert malicious == []
    assert approved == weights


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_async_filter_scores_half_precision_models_as_in_float32(
    run, monkeypatch, dtype
):
    generator = torch.Generator().manual_seed(7)
    half = [
        {
            "weight": (1 + 0.1 * torch.randn(64, generator=generator)).to(dtype),
            "batches": torch.tensor(5000 + client),
        }
        for client in range(4)
    ]
    full = [{**model, "weight": model["weight"].float()} for model in half]
    scores = []

    def detection_cos(distance):
        scores.append(distance.tolist())
        return np.array([3]), np.array([0, 1, 2])

    def approved(root, weights):
        module = importlib.import_module("detectors")
        monkeypatch.setattr(module, "detection_cos", detection_cos)
        arguments = (BASELINE, weights, weights, [1, 2, 3, 4], [0] * 4)
        return module.async_filter(*arguments)[1]

    assert run("half", approved, weights=half) == half[:3]
    run("full", approved, weights=full)
    assert scores[0] == scores[1]
