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
def server_attack(tmp_path, monkeypatch):
    """Let the server attack updates of any model, and return what it passes on."""
    clusters = SimpleNamespace(AgglomerativeClustering=None, KMeans=None)
    monkeypatch.setitem(sys.modules, "sklearn", SimpleNamespace(cluster=clusters))
    monkeypatch.setitem(sys.modules, "sklearn.cluster", clusters)
    monkeypatch.syspath_prepend(str(DETECTOR))
    server_class = importlib.import_module("detector_server").Server

    def run(name, attackers, baseline, updates, model=None, **settings):
        torch.manual_seed(1)
        clients = len(updates)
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
            require_model=lambda: model or torch.nn.Module(),
            compute_weight_deltas=lambda base, received: [
                {name: value - base[name] for name, value in weight.items()}
                for weight in received
            ],
        )
        server = SimpleNamespace(
            attacker_list=attackers,
            updates=[SimpleNamespace(client_id=i + 1) for i in range(clients)],
            _require_algorithm=lambda: algorithm,
        )
        weights = [
            {name: value.clone() for name, value in update.items()}
            for update in updates
        ]
        with configure_environment(config, runtime_root=tmp_path) as current:
            current.params["session_id"] = "run"
            Path(current.params["checkpoint_path"]).mkdir(parents=True, exist_ok=True)
            return server_class.weights_attacked(server, weights)

    return run


@pytest.fixture
def attack(server_attack):
    """Run an attack on updates that consist of one tensor."""

    def run(name, attackers, clients=4, updates=None, baseline=None, **settings):
        torch.manual_seed(1)
        if updates is None:
            updates = [torch.rand(4) for _ in range(clients)]
        if baseline is None:
            baseline = torch.zeros_like(updates[0])
        attacked = server_attack(
            name,
            attackers,
            {"weight": baseline},
            [{"weight": update} for update in updates],
            **settings,
        )
        return updates, [weight["weight"] for weight in attacked]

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


def noisy_updates(clients, drift=0.1):
    """Updates that share a small drift, as clients with different data send."""
    torch.manual_seed(1)
    return [drift + torch.randn(50) for _ in range(clients)]


@pytest.mark.parametrize("attackers", [[5], [3, 7], [1, 10]])
def test_fang_makes_krum_select_a_poisoned_update(attack, caplog, attackers):
    updates = noisy_updates(10)
    krum = importlib.import_module("aggregations").krum
    honest = krum(None, None, [{"weight": update} for update in updates])["weight"]

    with caplog.at_level("INFO"):
        received, attacked = attack("Fang", attackers, clients=10, updates=updates)

    assert "Fang attack found the strength" in caplog.text
    for client, (before, after) in enumerate(zip(received, attacked), start=1):
        assert torch.equal(before, after) == (client not in attackers)
    selected = krum(None, None, [{"weight": update} for update in attacked])["weight"]
    poisoned = [attacked[client - 1] for client in attackers]
    assert any(torch.equal(selected, update) for update in poisoned)
    # Every parameter moves against the change that Krum would have made.
    assert torch.equal(torch.sign(selected), -torch.sign(honest))
    # The attackers support each other from a distance of at most 0.01.
    for supporter in poisoned[1:]:
        assert 0 < torch.dist(poisoned[0], supporter) <= 0.0101


def test_fang_leaves_batch_normalization_buffers_honest(server_attack, caplog):
    torch.manual_seed(1)
    normalization = torch.nn.BatchNorm1d(8)
    model = torch.nn.Sequential(torch.nn.Linear(6, 8), normalization)
    parameters = dict(model.named_parameters())
    # A quiet channel, whose variance would become negative by the attack.
    torch.nn.init.constant_(normalization.get_buffer("running_var"), 1e-4)
    baseline = {name: value.detach() for name, value in model.state_dict().items()}
    updates = []
    for client in range(10):
        update = {}
        for name, value in baseline.items():
            if name in parameters:
                update[name] = value + 0.01 + 0.1 * torch.randn_like(value)
            elif value.is_floating_point():
                update[name] = value * (1 + 0.1 * torch.rand_like(value))
            else:
                # Clients count their batches, here with different amounts of data.
                update[name] = value + 300 + client % 2
        updates.append(update)

    with caplog.at_level("INFO"):
        attacked = server_attack("Fang", [3, 7], baseline, updates, model)

    assert "Fang attack found the strength" in caplog.text
    for client, (before, after) in enumerate(zip(updates, attacked), start=1):
        for name in baseline:
            assert after[name].dtype == before[name].dtype
            honest = client not in (3, 7) or name not in parameters
            assert torch.allclose(before[name], after[name], rtol=1e-3) == honest
    krum = importlib.import_module("aggregations").krum
    selected = krum(None, None, attacked)
    assert any(
        all(torch.equal(selected[name], attacked[index][name]) for name in parameters)
        for index in (2, 6)
    )


def test_fang_starts_from_the_received_global_model(attack):
    updates = noisy_updates(10)
    _, at_zero = attack("Fang", [3, 7], clients=10, updates=updates)
    baseline = torch.full((50,), 5.0)
    shifted = [update + baseline for update in updates]
    _, attacked = attack("Fang", [3, 7], clients=10, updates=shifted, baseline=baseline)
    for before, after in zip(at_zero, attacked):
        assert torch.allclose(before + baseline, after, atol=1e-4)


@pytest.mark.parametrize(
    ("clients", "attackers", "drift", "message"),
    [
        (6, [1, 2], 0.1, "needs more than 6 updates for 2 attackers"),
        (3, [1, 2, 3], 0.1, "needs more than 8 updates for 3 attackers"),
        (10, [3, 7], 100.0, "found no strength"),
    ],
    ids=["too_few", "attackers_only", "no_strength"],
)
def test_fang_says_why_it_leaves_the_updates_alone(
    attack, caplog, clients, attackers, drift, message
):
    updates = noisy_updates(clients, drift)
    received, attacked = attack("Fang", attackers, clients=clients, updates=updates)
    assert message in caplog.text
    assert all(torch.equal(a, b) for a, b in zip(received, attacked))
