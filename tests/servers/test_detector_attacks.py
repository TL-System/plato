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


@pytest.fixture
def lie(attack, tmp_path):
    """Give both variants the same scale and no momentum."""
    importance = tmp_path / "map.pt"
    torch.save(torch.arange(4), importance)

    def run(name, clients, count):
        return attack(
            name,
            list(range(1, count + 1)),
            clients=clients,
            map_path=str(importance),
            sparsity=0.5,
            shrink_level=1.0,
            inflation_level=1.0,
            low_momentum=0.0,
        )

    return run


@pytest.mark.parametrize("name", ["LIE", "Oblivion-lie"])
@pytest.mark.parametrize(
    ("clients", "count", "strength"),
    [(50, 24, 1.750686), (100, 20, 0.495850), (5, 2, 0.841621)],
)
def test_lie_strength_in_standard_deviations(lie, name, clients, count, strength):
    original, sent = lie(name, clients, count)
    sample = torch.stack(original[:count])
    shift = strength * sample.std(0)
    if name == "LIE":
        expected = sample - shift
    else:
        expected = (sample.mean(0) + shift).expand_as(sample)
    torch.testing.assert_close(torch.stack(sent[:count]), expected)


@pytest.mark.parametrize("name", ["LIE", "Oblivion-lie"])
def test_lie_skips_a_majority_with_no_finite_quantile(lie, name, caplog):
    original, sent = lie(name, 4, 3)
    assert "LIE" in caplog.text
    torch.testing.assert_close(sent, original)


@pytest.mark.parametrize("name", ["Min-Max", "Min-Sum"])
def test_each_sent_update_is_the_farthest_feasible_one(attack, name):
    # The mean is (3, 0). Both original updates are one unit from it, so
    # the two pairwise distance sums agree regardless of the bound used.
    baseline = torch.tensor([50.0, -80.0])
    deltas = torch.tensor([[3.0, 1.0], [3.0, -1.0], [0.0, 0.0], [1.0, 2.0]])
    _, sent = attack(name, [1, 2], updates=baseline + deltas, baseline=baseline)
    for weights in sent[:2]:
        update = weights - baseline
        distances = (update - deltas[:2]).square().sum(1)
        if name == "Min-Max":
            assert distances.max() <= 4.0001
            step = 3**0.5
        else:
            assert distances.sum() <= 4.0001
            step = 1.0
        torch.testing.assert_close(
            update, torch.tensor([3 - step, 0.0]), atol=2e-5, rtol=0
        )


def test_min_sum_uses_the_largest_distance_sum_of_the_paper(attack):
    # The mean is 4. The sums of squared distances are 18, 9 and 9.
    updates = [torch.tensor([x]) for x in (6.0, 3.0, 3.0, 1.0)]
    _, sent = attack("Min-Sum", [1, 2, 3], updates=updates)
    for weights in sent[:3]:
        torch.testing.assert_close(weights, torch.tensor([2.0]))
        distances = sum((weights - update).square() for update in updates[:3])
        torch.testing.assert_close(distances, torch.tensor([18.0]))


@pytest.mark.parametrize("name", ["Min-Max", "Min-Sum"])
def test_zero_mean_has_no_direction_to_move_in(attack, name):
    updates = [torch.tensor([x]) for x in (-1.0, 1.0, 2.0, 3.0)]
    _, sent = attack(name, [1, 2], updates=updates)
    assert all(weight.item() == 0.0 for weight in sent[:2])


@pytest.mark.parametrize("name", ["Min-Max", "Min-Sum"])
@pytest.mark.parametrize("batches", [104, 105])
def test_distance_limit_survives_integer_batch_counters(server_attack, name, batches):
    baseline = {"weight": torch.zeros(2), "batches": torch.tensor(100)}
    received = [
        {"weight": torch.tensor([0.1, y]), "batches": torch.tensor(104)}
        for y in (0.05, -0.05, 0.0, 0.01)
    ]
    received[1]["batches"] = torch.tensor(batches)
    sent = server_attack(name, [1, 2], baseline, received)
    bound = 0.1**2 + (batches - 104) ** 2
    torch.testing.assert_close(sent[0], sent[1])
    for model in sent[:2]:
        assert model["weight"][0] < 0.1
        squared = [
            torch.dist(model["weight"], w["weight"]) ** 2
            + (model["batches"] - w["batches"]) ** 2
            for w in received[:2]
        ]
        score = max(squared) if name == "Min-Max" else sum(squared)
        assert score <= bound + 1e-6


@pytest.fixture
def oblivion(attack, tmp_path):
    """Return the mean update of three attackers, and what they send instead."""
    importance = tmp_path / "map.pt"
    torch.save(torch.tensor([0.1, 0.2, 0.3, 0.4]), importance)

    def run(name):
        received, attacked = attack(
            name,
            [1, 2, 3],
            updates=[5 + torch.rand(4) for _ in range(6)],
            baseline=torch.full((4,), 5.0),
            map_path=str(importance),
            sparsity=0.5,
            shrink_level=0.5,
            inflation_level=2.0,
            low_momentum=0.5,
        )
        return torch.stack(received[:3]).mean(0), attacked[:3]

    return run


@pytest.mark.parametrize("name", OBLIVION)
def test_oblivion_replaces_the_attackers_weights(oblivion, name):
    mean, poisoned = oblivion(name)
    # Weights are about 5. Added to the attackers' own, they would be about 10.
    assert all(torch.dist(weight, mean) < 2 for weight in poisoned)
    assert all(torch.equal(weight, poisoned[0]) for weight in poisoned)


@pytest.mark.parametrize("name", ["Oblivion-minmax", "Oblivion-minsum"])
def test_oblivion_finds_a_strength_below_the_spread(oblivion, name):
    mean, poisoned = oblivion(name)
    # Without a strength, the attackers send the plain mean of their updates.
    assert torch.dist(poisoned[0], mean) > 0.01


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


@pytest.mark.parametrize("seed", [1, 6])
def test_fang_poisons_only_the_parameters_of_batch_normalization(
    server_attack, caplog, seed
):
    torch.manual_seed(seed)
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
            elif name.endswith("running_mean"):
                # It differs more between clients than all parameters together.
                update[name] = value + 4.0 * torch.randn_like(value)
            elif value.is_floating_point():
                update[name] = value * (1 + torch.rand_like(value))
            else:
                # Clients count their batches, here with different amounts of data.
                update[name] = value + 300 + client % 2
        updates.append(update)

    krum = importlib.import_module("aggregations").krum
    honest = krum(None, None, updates)

    with caplog.at_level("INFO"):
        attacked = server_attack("Fang", [3, 7], baseline, updates, model)

    assert "Fang attack found the strength" in caplog.text
    poisoned = [attacked[2], attacked[6]]
    for before, after in zip(updates, attacked):
        for name, value in after.items():
            assert value.dtype == before[name].dtype
            if (
                not any(after is item for item in poisoned)
                or not value.is_floating_point()
            ):
                assert torch.equal(value, before[name])
            elif name not in parameters:
                assert torch.allclose(value, honest[name])
            else:
                assert not torch.allclose(value, baseline[name])

    def krum_selects_a_poisoned_update():
        selected = krum(None, None, attacked)["0.weight"]
        return any(torch.equal(selected, update["0.weight"]) for update in poisoned)

    assert krum_selects_a_poisoned_update()
    # The search starts high enough: twice the strength is too much for Krum.
    for update in poisoned:
        for name in parameters:
            update[name] += update[name] - baseline[name]
    assert not krum_selects_a_poisoned_update()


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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("name", [*ATTACKS, "Fang"])
def test_half_precision_updates_are_attacked_as_in_float32(
    server_attack, tmp_path, name, dtype
):
    importance = tmp_path / "map.pt"
    torch.save(torch.rand(65, generator=torch.Generator().manual_seed(2)), importance)
    torch.manual_seed(7)
    # The server's model stays in 32 bits when clients quantize their updates.
    baseline = {"weight": torch.ones(64), "batches": torch.tensor(5000)}
    half = [
        {
            "weight": (1 + 0.1 * torch.randn(64)).to(dtype),
            "batches": torch.tensor(5010 + client),
        }
        for client in range(10)
    ]
    full = [{**update, "weight": update["weight"].float()} for update in half]

    def run(updates):
        for history in tmp_path.rglob("detector_run_*"):
            history.unlink()
        return server_attack(
            name,
            [1, 2, 3],
            baseline,
            updates,
            map_path=str(importance),
            sparsity=0.5,
            shrink_level=0.5,
            inflation_level=2.0,
            low_momentum=0.5,
        )

    for before, after, expected in zip(half, run(half), run(full)):
        # Fang starts from the server's model, which is not in half precision.
        if name != "Fang":
            assert after["weight"].dtype == before["weight"].dtype
        assert torch.equal(
            after["weight"], expected["weight"].to(after["weight"].dtype)
        )
        assert torch.equal(after["batches"], expected["batches"])
