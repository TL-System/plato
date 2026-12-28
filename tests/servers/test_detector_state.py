"""The detector example's history between rounds belongs to one run."""

import importlib
import itertools
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.integration.utils import build_minimal_config, configure_environment

DETECTOR = Path(__file__).resolve().parents[2] / "examples/detector"
BASELINE = {"weight": torch.zeros(2)}


def afa(root):
    updates = [SimpleNamespace(client_id=1), SimpleNamespace(client_id=2)]
    weights = [
        {"weight": torch.tensor([1.0, 0.0])},
        {"weight": torch.tensor([0.0, 1.0])},
    ]
    module = importlib.import_module("aggregations")
    return module.afa(updates, BASELINE, weights)["weight"].tolist()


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
def test_a_new_run_never_continues_from_saved_history(
    tmp_path, monkeypatch, use_history, resumes
):
    clusters = SimpleNamespace(AgglomerativeClustering=None, KMeans=None)
    monkeypatch.setitem(sys.modules, "sklearn", SimpleNamespace(cluster=clusters))
    monkeypatch.setitem(sys.modules, "sklearn.cluster", clusters)
    monkeypatch.syspath_prepend(str(DETECTOR))
    detectors = importlib.import_module("detectors")
    monkeypatch.setattr(detectors, "detection", lambda scores: ([], [0, 1]))
    monkeypatch.setattr(detectors, "lbfgs", lambda *records: torch.zeros(2))
    monkeypatch.chdir(tmp_path)
    config = build_minimal_config()
    config["clients"].update(total_clients=2, per_round=2, attacker_ids="1")
    config["server"]["staleness_bound"] = 5
    config["algorithm"].update(high_momentum=0.5, low_momentum=0.5)

    def run(session, process):
        monkeypatch.setattr(os, "getpid", lambda: process)
        with configure_environment(config, runtime_root=tmp_path) as current:
            current.params["session_id"] = session
            Path(current.params["checkpoint_path"]).mkdir(parents=True, exist_ok=True)
            return use_history(tmp_path)

    first = run("first", process=1)
    assert run("first", process=1) != first
    # A resumed server is a new process with the same session ID.
    assert (run("first", process=2) != first) == resumes
    assert run("second", process=1) == first
