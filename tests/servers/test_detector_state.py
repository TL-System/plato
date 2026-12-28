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
    config["clients"].update(total_clients=2, per_round=2, attacker_ids="1")
    config["server"]["staleness_bound"] = 20
    config["algorithm"].update(low_momentum=0.5)

    def start_process():
        monkeypatch.delitem(sys.modules, "detectors", raising=False)
        detectors = importlib.import_module("detectors")
        monkeypatch.setattr(detectors, "detection", lambda scores: ([], [0, 1]))
        monkeypatch.setattr(detectors, "lbfgs", lambda *records: torch.zeros(2))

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
    ("use_history", "resumes"),
    [
        (afa, True),
        (smoothing, True),
        (detector("async_filter"), True),
        (detector("fl_detector"), False),
    ],
    ids=["afa", "attack", "async_filter", "fl_detector"],
)
def test_a_new_run_never_continues_from_saved_history(run, use_history, resumes):
    first = run("first", use_history)
    assert run("first", use_history) != first
    # A resumed server is a new process with the same session ID.
    resumed = run("first", use_history, new_process=True)
    assert (resumed != first) == resumes
    assert run("second", use_history) == first


def test_afa_counts_a_repeated_round_once(run):
    expected = [run("whole", afa, current_round=number) for number in (1, 2, 3)]
    assert len({str(result) for result in expected}) == 3
    # The server stops after it aggregates round 2, but before its checkpoint.
    interrupted = [run("stopped", afa, current_round=number) for number in (1, 2)]
    interrupted.pop()
    interrupted += [run("stopped", afa, current_round=number) for number in (2, 3)]
    assert interrupted == expected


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
