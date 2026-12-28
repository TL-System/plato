"""The detector server can run the attacks that a configuration names."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.integration.utils import build_minimal_config, configure_environment

DETECTOR = Path(__file__).resolve().parents[2] / "examples/detector"
ATTACKS = [
    "LIE",
    "Min-Max",
    "Min-Sum",
    "Lambda_attack",
    "Gassian_attack",
    "Oblivion-lie",
    "Oblivion-minmax",
    "Oblivion-minsum",
]
OBLIVION = [name for name in ATTACKS if "Oblivion" in name]


@pytest.fixture
def attack(tmp_path, monkeypatch):
    clusters = SimpleNamespace(AgglomerativeClustering=None, KMeans=None)
    monkeypatch.setitem(sys.modules, "sklearn", SimpleNamespace(cluster=clusters))
    monkeypatch.setitem(sys.modules, "sklearn.cluster", clusters)
    monkeypatch.syspath_prepend(str(DETECTOR))
    server_class = importlib.import_module("detector_server").Server

    def run(name, attackers, clients=4, **settings):
        torch.manual_seed(1)
        baseline = {"weight": torch.zeros(4)}
        weights = [{"weight": torch.rand(4)} for _ in range(clients)]
        received = [weight["weight"].clone() for weight in weights]
        config = build_minimal_config()
        config["clients"].update(
            total_clients=clients,
            per_round=clients,
            attack_type=name,
            attacker_ids=",".join(map(str, attackers)),
            lambada_value=2,
        )
        config["algorithm"].update(settings)
        algorithm = SimpleNamespace(
            extract_weights=lambda: baseline,
            compute_weight_deltas=lambda _, updates: updates,
        )
        server = SimpleNamespace(
            attacker_list=attackers,
            updates=[SimpleNamespace(client_id=i + 1) for i in range(clients)],
            _require_algorithm=lambda: algorithm,
        )
        with configure_environment(config, runtime_root=tmp_path) as current:
            current.params["session_id"] = "run"
            Path(current.params["checkpoint_path"]).mkdir(parents=True, exist_ok=True)
            attacked = server_class.weights_attacked(server, weights)
        return received, [weight["weight"] for weight in attacked]

    return run


@pytest.mark.parametrize("attackers", [[1], [1, 2]], ids=["one", "two"])
@pytest.mark.parametrize("name", ATTACKS)
def test_server_runs_the_configured_attack(attack, tmp_path, name, attackers):
    importance = tmp_path / "map.pt"
    torch.save(torch.tensor([0.1, 0.2, 0.3, 0.4]), importance)
    received, attacked = attack(
        name,
        attackers,
        map_path=str(importance),
        sparsity=0.5,
        shrink_level=0.5,
        inflation_level=2.0,
        low_momentum=0.5,
    )
    for client, (before, after) in enumerate(zip(received, attacked), start=1):
        assert torch.isfinite(after).all()
        if client not in attackers:
            assert torch.equal(before, after)
        elif len(attackers) > 1:
            # Alone, an attacker has no spread to hide in, so some attacks do nothing.
            assert not torch.equal(before, after)


@pytest.mark.parametrize("name", OBLIVION)
def test_seven_attackers_of_a_hundred_need_no_other_setting(attack, tmp_path, name):
    importance = tmp_path / "map.pt"
    torch.save(torch.tensor([0.1, 0.2, 0.3, 0.4]), importance)
    received, attacked = attack(
        name,
        list(range(1, 8)),
        clients=100,
        map_path=str(importance),
        sparsity=0.5,
        shrink_level=0.5,
        inflation_level=2.0,
        low_momentum=0.5,
    )
    changed = [not torch.equal(a, b) for a, b in zip(received, attacked)]
    assert changed == [True] * 7 + [False] * 93


@pytest.mark.parametrize("name", OBLIVION)
def test_a_missing_importance_map_is_named(attack, name):
    with pytest.raises(AttributeError, match="map_path"):
        attack(name, [1, 2], low_momentum=0.5)
