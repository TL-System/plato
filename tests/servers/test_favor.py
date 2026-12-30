"""Unit and end-to-end tests for the Favor client selection example."""

from __future__ import annotations

import importlib
import json
import math
import os
import random
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from plato.servers.strategies.base import ServerContext
from plato.utils import toml_writer
from tests.integration.startup_harness import available_port

REPO = Path(__file__).resolve().parents[2]
FAVOR_DIR = REPO / "examples/client_selection/favor"


def _import_favor(module_name: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(FAVOR_DIR))
    return importlib.import_module(module_name)


def _write_idx_images(path: Path, images: np.ndarray) -> None:
    count, rows, cols = images.shape
    header = struct.pack(">4I", 2051, count, rows, cols)
    path.write_bytes(header + images.astype(np.uint8).tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray) -> None:
    header = struct.pack(">2I", 2049, len(labels))
    path.write_bytes(header + labels.astype(np.uint8).tobytes())


def _create_tiny_mnist(root: Path, *, per_class_train: int = 12, test_count: int = 20):
    raw = root / "MNIST/raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    train_labels = np.repeat(np.arange(10, dtype=np.uint8), per_class_train)
    train_images = rng.integers(
        0, 256, size=(len(train_labels), 28, 28), dtype=np.uint8
    )
    # Encode the label into a bright patch so even tiny runs have signal.
    for index, label in enumerate(train_labels):
        train_images[index, 2:6, 2 + int(label) * 2 : 4 + int(label) * 2] = 255

    test_labels = np.arange(test_count, dtype=np.uint8) % 10
    test_images = rng.integers(0, 256, size=(test_count, 28, 28), dtype=np.uint8)
    for index, label in enumerate(test_labels):
        test_images[index, 2:6, 2 + int(label) * 2 : 4 + int(label) * 2] = 255

    _write_idx_images(raw / "train-images-idx3-ubyte", train_images)
    _write_idx_labels(raw / "train-labels-idx1-ubyte", train_labels)
    _write_idx_images(raw / "t10k-images-idx3-ubyte", test_images)
    _write_idx_labels(raw / "t10k-labels-idx1-ubyte", test_labels)


def test_model_has_431080_weights_and_mnist_shape(monkeypatch):
    favor_model = _import_favor("favor_model", monkeypatch)
    model = favor_model.Model()
    assert sum(param.numel() for param in model.parameters()) == 431_080
    outputs = model(torch.zeros(4, 1, 28, 28))
    assert outputs.shape == (4, 10)


@pytest.mark.parametrize(
    "dominant_share, expected_main, expected_other_bounds",
    [
        (0.8, 48, (1, 2)),
        (0.5, 30, (3, 4)),
        (1.0, 60, (0, 0)),
    ],
)
def test_split_one_label_shares_no_overlap_and_repeatable(
    monkeypatch, dominant_share, expected_main, expected_other_bounds
):
    favor_data = _import_favor("favor_data", monkeypatch)
    targets = np.repeat(np.arange(10), 600)

    partitions_a = favor_data.build_client_partitions(
        targets,
        total_clients=100,
        partition_size=60,
        seed=7,
        dominant_share=dominant_share,
    )
    partitions_b = favor_data.build_client_partitions(
        targets,
        total_clients=100,
        partition_size=60,
        seed=7,
        dominant_share=dominant_share,
    )
    partitions_c = favor_data.build_client_partitions(
        targets,
        total_clients=100,
        partition_size=60,
        seed=8,
        dominant_share=dominant_share,
    )

    assert partitions_a == partitions_b
    assert partitions_a != partitions_c

    all_indices: list[int] = []
    main_label_counts: Counter[int] = Counter()
    lo, hi = expected_other_bounds
    for client_id in range(1, 101):
        indices = partitions_a[client_id]
        assert len(indices) == 60
        assert len(set(indices)) == 60
        all_indices.extend(indices)

        counts = Counter(int(targets[idx]) for idx in indices)
        main_label, main_count = counts.most_common(1)[0]
        assert main_count == expected_main
        main_label_counts[main_label] += 1
        for label in range(10):
            if label != main_label:
                assert lo <= counts[label] <= hi

    assert len(all_indices) == 6000
    assert len(set(all_indices)) == 6000
    assert all(main_label_counts[label] == 10 for label in range(10))


def test_split_two_labels_and_imbalanced_mnist_counts(monkeypatch):
    favor_data = _import_favor("favor_data", monkeypatch)

    # Balanced two-label split (50% + 50%) has no overlap.
    balanced_targets = np.repeat(np.arange(10), 600)
    two_label_parts = favor_data.build_client_partitions(
        balanced_targets,
        total_clients=100,
        partition_size=60,
        seed=3,
        dominant_share="two_labels",
    )
    seen: set[int] = set()
    for client_id in range(1, 101):
        indices = two_label_parts[client_id]
        assert len(indices) == 60
        counts = Counter(int(balanced_targets[idx]) for idx in indices)
        assert sorted(counts.values()) == [30, 30]
        assert len(counts) == 2
        seen.update(indices)
    assert len(seen) == 6000

    # Real MNIST class counts cannot satisfy 6000 per class without minimal reuse.
    mnist_counts = [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949]
    mnist_targets = np.concatenate(
        [np.full(count, label, dtype=np.int64) for label, count in enumerate(mnist_counts)]
    )
    parts = favor_data.build_client_partitions(
        mnist_targets,
        total_clients=100,
        partition_size=600,
        seed=1,
        dominant_share=0.8,
    )
    usage: Counter[int] = Counter()
    for client_id in range(1, 101):
        indices = parts[client_id]
        assert len(indices) == 600
        assert len(set(indices)) == 600
        counts = Counter(int(mnist_targets[idx]) for idx in indices)
        main_label, main_count = counts.most_common(1)[0]
        assert main_count == 480
        for label in range(10):
            if label != main_label:
                assert counts[label] in (13, 14)
        usage.update(indices)

    # Classes with >= 6000 images (1, 3, 7) have zero overlap; short classes reuse
    # only the exact deficit (1138 total) after using every image once.
    offset = 0
    total_reused = 0
    for label, count in enumerate(mnist_counts):
        class_indices = range(offset, offset + count)
        offset += count
        used_counts = [usage[idx] for idx in class_indices]
        if count >= 6000:
            assert max(used_counts) == 1
        else:
            assert min(used_counts) == 1
            assert max(used_counts) == 2
            total_reused += sum(c - 1 for c in used_counts)
    assert total_reused == sum(max(0, 6000 - c) for c in mnist_counts)


def test_kcenter_groups_separate_clusters_and_selects_one_per_group(monkeypatch):
    selection = _import_favor("favor_selection_strategy", monkeypatch)

    centers = [
        torch.tensor([0.0, 0.0, 0.0]),
        torch.tensor([10.0, 0.0, 0.0]),
        torch.tensor([0.0, 10.0, 0.0]),
    ]
    weights_by_client: dict[int, torch.Tensor] = {}
    expected_clusters: list[set[int]] = [set(), set(), set()]
    for cid in range(1, 13):
        cluster_idx = (cid - 1) % 3
        jitter = torch.tensor([0.01 * cid, -0.01 * cid, 0.005 * cid])
        weights_by_client[cid] = centers[cluster_idx] + jitter
        expected_clusters[cluster_idx].add(cid)

    groups = selection.kcenter_clusters(
        weights_by_client, num_clusters=3, rng=random.Random(1)
    )
    assert len(groups) == 3
    assert {frozenset(group) for group in groups} == {
        frozenset(cluster) for cluster in expected_clusters
    }

    strategy = selection.KCenterSelectionStrategy()
    strategy.groups = groups
    pool = list(range(1, 13))

    def draw_sequence(seed: int) -> list[list[int]]:
        context = ServerContext()
        context.rng.seed(seed)
        draws = []
        for _ in range(10):
            chosen = strategy.select_clients(pool, 3, context)
            assert len(chosen) == 3
            assert len(set(chosen)) == 3
            for group in groups:
                assert len(set(chosen) & set(group)) == 1
            draws.append(chosen)
        return draws

    assert draw_sequence(42) == draw_sequence(42)
    assert draw_sequence(42) != draw_sequence(43)


def test_reward_matches_hand_computed_values(monkeypatch):
    favor_agent = _import_favor("favor_agent", monkeypatch)

    # Reward formula: r = 64^(accuracy - target) - 1.
    # 1. accuracy == target (0.99, 0.99): 64^0 - 1 = 1 - 1 = 0.0
    assert favor_agent.compute_reward(0.99, 0.99) == pytest.approx(0.0)
    # 2. accuracy - target = -0.5: 64^(-1/2) - 1 = 1/8 - 1 = -0.875
    assert favor_agent.compute_reward(0.5, 1.0) == pytest.approx(-0.875)
    assert favor_agent.compute_reward(0.4, 0.9) == pytest.approx(-0.875)
    # 3. accuracy - target = -1.0: 64^(-1) - 1 = 1/64 - 1 = -63/64 = -0.984375
    assert favor_agent.compute_reward(0.0, 1.0) == pytest.approx(-63.0 / 64.0)
    # 4. accuracy - target = -0.25: 64^(-1/4) - 1 = 1/sqrt(8) - 1 = sqrt(2)/4 - 1
    assert favor_agent.compute_reward(0.65, 0.9) == pytest.approx(
        math.sqrt(2.0) / 4.0 - 1.0
    )


def test_ddqn_target_matches_hand_computed_values(monkeypatch):
    favor_agent = _import_favor("favor_agent", monkeypatch)

    # Build two 2-layer MLPs with state_dim=2, hidden_dim=2, num_actions=3 where
    # ReLU(fc1(s)) == s for positive inputs (fc1 = I, bias = 0).
    # online_net(s) = W_online @ s + b_online
    # target_net(s) = W_target @ s + b_target
    online_net = favor_agent.QNetwork(state_dim=2, num_actions=3, hidden_dim=2)
    target_net = favor_agent.QNetwork(state_dim=2, num_actions=3, hidden_dim=2)
    with torch.no_grad():
        for net in (online_net, target_net):
            net.fc1.weight.copy_(torch.eye(2))
            net.fc1.bias.zero_()

        # Row 0: s_next = [1, 2]
        #   online_net([1, 2]) = [1*1 + 0*2, 0*1 + 3*2, 2*1 + 1*2] = [1, 6, 4] -> argmax = 1
        #   target_net([1, 2]) = [10, 3, 20] -> value at action 1 is 3.0 (not max 20.0!)
        #   r = -0.5, gamma = 0.9, reached_target = False:
        #   target = -0.5 + 0.9 * 3.0 = 2.2
        # Row 1: s_next = [4, 1]
        #   online_net([4, 1]) = [4, 3, 9] -> argmax = 2
        #   target_net([4, 1]) = [10, 3, 20] -> value at action 2 is 20.0
        #   r = -0.25, gamma = 0.9, reached_target = False:
        #   target = -0.25 + 0.9 * 20.0 = 17.75
        # Row 2: s_next = [4, 1], r = 0.0, reached_target = True:
        #   target = 0.0 (terminal: no bootstrap term)
        # Row 3: s_next = [1, 2], r = -0.1, reached_target = True:
        #   target = -0.1 (terminal: only r_t)
        online_net.fc2.weight.copy_(
            torch.tensor([[1.0, 0.0], [0.0, 3.0], [2.0, 1.0]])
        )
        online_net.fc2.bias.zero_()
        target_net.fc2.weight.zero_()
        target_net.fc2.bias.copy_(torch.tensor([10.0, 3.0, 20.0]))

    next_states = torch.tensor(
        [[1.0, 2.0], [4.0, 1.0], [4.0, 1.0], [1.0, 2.0]], dtype=torch.float32
    )
    rewards = torch.tensor([-0.5, -0.25, 0.0, -0.1], dtype=torch.float32)
    reached_target = torch.tensor([False, False, True, True], dtype=torch.bool)

    targets = favor_agent.ddqn_targets(
        rewards, next_states, reached_target, online_net, target_net, discount=0.9
    )
    torch.testing.assert_close(
        targets, torch.tensor([2.2, 17.75, 0.0, -0.1], dtype=torch.float32)
    )


def test_state_updates_only_global_and_selected_device_weights(monkeypatch):
    favor_agent = _import_favor("favor_agent", monkeypatch)
    selection = _import_favor("favor_selection_strategy", monkeypatch)

    agent = favor_agent.FavorAgent(
        num_clients=4,
        pca_components=3,
        hidden_units=8,
        random_rounds=10,
        replay_capacity=20,
        replay_batch_size=4,
        seed=1,
    )
    strategy = selection.FavorSelectionStrategy(agent=agent, training=True)

    initial_global = {"w": torch.tensor([0.0, 0.0, 0.0, 0.0])}
    initial_clients = {
        1: {"w": torch.tensor([1.0, 0.0, 0.0, 0.0])},
        2: {"w": torch.tensor([0.0, 2.0, 0.0, 0.0])},
        3: {"w": torch.tensor([0.0, 0.0, 3.0, 0.0])},
        4: {"w": torch.tensor([0.0, 0.0, 0.0, 4.0])},
    }
    strategy.initialize_profiles(initial_global, initial_clients)
    assert strategy.state_matrix is not None
    assert strategy.current_state().shape == (5 * 3,)

    before = strategy.state_matrix.clone()
    strategy.last_state = strategy.current_state()
    strategy.last_selected = [2]

    new_global = {"w": torch.tensor([0.5, 0.5, 0.5, 0.5])}
    new_client_2 = {"w": torch.tensor([0.0, 5.0, 1.0, 0.0])}
    updates = [SimpleNamespace(client_id=2, payload=new_client_2)]

    strategy.record_round_outcome(
        updates,
        new_global,
        accuracy=0.5,
        target=0.99,
        reached_target=False,
    )

    after = strategy.state_matrix
    assert not torch.allclose(after[0], before[0])
    assert not torch.allclose(after[2], before[2])
    torch.testing.assert_close(after[1], before[1])
    torch.testing.assert_close(after[3], before[3])
    torch.testing.assert_close(after[4], before[4])

    assert agent.pca is not None
    torch.testing.assert_close(after[0], agent.pca.transform(new_global["w"]))
    torch.testing.assert_close(after[2], agent.pca.transform(new_client_2["w"]))


def test_agent_exploration_and_save_load_without_pickle(tmp_path, monkeypatch):
    favor_agent = _import_favor("favor_agent", monkeypatch)

    agent = favor_agent.FavorAgent(
        num_clients=4,
        pca_components=3,
        hidden_units=8,
        discount=0.95,
        lr=1e-3,
        target_update_steps=2,
        random_rounds=3,
        replay_capacity=16,
        replay_batch_size=2,
        updates_per_round=1,
        seed=5,
    )
    matrix = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 4.0],
        ]
    )
    agent.set_pca(favor_agent.WeightPCA.fit(matrix, n_components=3))

    # Populate transitions across random_rounds so training updates and target copy run.
    state_dim = 5 * 3
    for step in range(5):
        s = torch.full((state_dim,), float(step))
        s_next = torch.full((state_dim,), float(step + 1))
        chosen = agent.select_clients(s, [1, 2, 3, 4], 1, training=True)
        assert len(chosen) == 1
        agent.observe(s, chosen[0], -0.5, s_next, reached_target=(step == 4))

    assert agent.total_env_steps == 5
    assert agent.train_steps > 0
    assert len(agent.replay) == 5

    # Set moderate Q-values so softmax explores sub-optimal actions (fails if greedy),
    # while eval mode deterministically picks the top-K highest Q-values.
    with torch.no_grad():
        agent.online_net.fc1.weight.zero_()
        agent.online_net.fc1.bias.zero_()
        agent.online_net.fc2.weight.zero_()
        agent.online_net.fc2.bias.copy_(torch.tensor([0.0, 2.0, 1.0, -2.0]))

    probe_state = torch.zeros(state_dim)
    assert agent.select_clients(probe_state, [1, 2, 3, 4], 2, training=False) == [2, 3]
    softmax_draws = Counter(
        agent.select_clients(probe_state, [1, 2, 3, 4], 1, training=True)[0]
        for _ in range(200)
    )
    assert softmax_draws[2] > softmax_draws[3] > 10
    assert len(softmax_draws) >= 3

    # Warm-up rounds draw uniformly even when one action has a huge Q-value.
    saved_steps = agent.total_env_steps
    agent.total_env_steps = 0
    with torch.no_grad():
        agent.online_net.fc2.bias.copy_(torch.tensor([-20.0, 20.0, -20.0, -20.0]))
    warmup_draws = {
        agent.select_clients(probe_state, [1, 2, 3, 4], 1, training=True)[0]
        for _ in range(40)
    }
    assert len(warmup_draws) >= 3
    agent.total_env_steps = saved_steps

    agent.episodes_completed = 2
    agent.limit_endings = 1
    agent.target_endings = 1

    save_dir = tmp_path / "saved_agent"
    agent.save(save_dir)

    assert {path.suffix for path in save_dir.iterdir()} == {".safetensors", ".json"}

    loaded = favor_agent.FavorAgent.load(save_dir)
    assert loaded.total_env_steps == agent.total_env_steps
    assert loaded.train_steps == agent.train_steps
    assert loaded.episodes_completed == 2
    assert loaded.limit_endings == 1
    assert loaded.target_endings == 1
    assert len(loaded.replay) == len(agent.replay)
    assert loaded.pca is not None and agent.pca is not None
    torch.testing.assert_close(loaded.pca.mean, agent.pca.mean)
    torch.testing.assert_close(loaded.pca.components, agent.pca.components)
    for (k1, v1), (k2, v2) in zip(
        agent.online_net.state_dict().items(),
        loaded.online_net.state_dict().items(),
        strict=True,
    ):
        assert k1 == k2
        torch.testing.assert_close(v1, v2)
    for (k1, v1), (k2, v2) in zip(
        agent.target_net.state_dict().items(),
        loaded.target_net.state_dict().items(),
        strict=True,
    ):
        assert k1 == k2
        torch.testing.assert_close(v1, v2)

    # Restored exploration RNG draws the exact same sequence.
    with torch.no_grad():
        agent.online_net.fc2.bias.zero_()
        loaded.online_net.fc2.bias.zero_()
    draws_original = [
        agent.select_clients(probe_state, [1, 2, 3, 4], 1, training=True)[0]
        for _ in range(10)
    ]
    draws_loaded = [
        loaded.select_clients(probe_state, [1, 2, 3, 4], 1, training=True)[0]
        for _ in range(10)
    ]
    assert draws_loaded == draws_original


def test_two_short_episodes_from_documented_command(tmp_path):
    data_dir = tmp_path / "data"
    _create_tiny_mnist(data_dir, per_class_train=12, test_count=20)
    port = available_port()

    train_config = {
        "clients": {
            "type": "simple",
            "total_clients": 10,
            "per_round": 1,
            "do_test": False,
            "shutdown_delay": 0,
        },
        "server": {
            "address": "127.0.0.1",
            "port": port,
            "do_test": True,
            "random_seed": 1,
            "favor": {
                "selection": "favor",
                "mode": "train",
                "agent_path": "favor_agent",
                "episodes": 2,
                "pca_components": 8,
                "hidden_units": 32,
                "reward_base": 64.0,
                "discount": 0.99,
                "lr": 0.0001,
                "target_update_steps": 2,
                "random_rounds": 2,
                "replay_capacity": 50,
                "replay_batch_size": 2,
                "updates_per_round": 1,
            },
        },
        "data": {
            "datasource": "Torchvision",
            "dataset_name": "MNIST",
            "download": False,
            "data_path": "data",
            "partition_size": 10,
            "sampler": "all_inclusive",
            "dominant_share": 0.8,
            "random_seed": 1,
        },
        "trainer": {
            "type": "basic",
            "rounds": 2,
            "target_accuracy": 0.99,
            "epochs": 1,
            "batch_size": 5,
            "optimizer": "SGD",
            "model_name": "favor_mnist",
        },
        "algorithm": {"type": "fedavg"},
        "results": {
            "types": "round, accuracy, elapsed_time",
            "result_path": "results/train",
        },
        "parameters": {
            "optimizer": {"lr": 0.01, "momentum": 0.5, "weight_decay": 0.0}
        },
    }
    train_toml = tmp_path / "train.toml"
    toml_writer.dump(train_config, train_toml)

    env = {**os.environ, "PYTHONPATH": str(REPO)}
    env.pop("config_file", None)

    result = subprocess.run(
        [
            sys.executable,
            str(FAVOR_DIR / "train_agent.py"),
            "-c",
            str(train_toml),
            "-b",
            str(tmp_path),
            "--cpu",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    agent_dir = tmp_path / "favor_agent"
    state = json.loads((agent_dir / "state.json").read_text(encoding="utf-8"))
    assert state["episodes_completed"] == 2
    assert state["total_env_steps"] == 4
    assert state["train_steps"] >= 2
    assert state["limit_endings"] + state["target_endings"] == 2
    assert (agent_dir / "pca.safetensors").is_file()
    assert (agent_dir / "networks.safetensors").is_file()
    assert (agent_dir / "replay.safetensors").is_file()

    history_lines = (
        (agent_dir / "episode_history.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(history_lines) == 2

    # Evaluate the trained agent once with top-K selection (K=2).
    eval_config = {
        **train_config,
        "clients": {**train_config["clients"], "per_round": 2},
        "server": {
            **train_config["server"],
            "port": available_port(),
            "favor": {**train_config["server"]["favor"], "mode": "eval"},
        },
        "results": {
            "types": "round, accuracy, elapsed_time",
            "result_path": "results/eval",
        },
    }
    eval_toml = tmp_path / "eval.toml"
    toml_writer.dump(eval_config, eval_toml)
    eval_result = subprocess.run(
        [
            sys.executable,
            str(FAVOR_DIR / "favor.py"),
            "-c",
            str(eval_toml),
            "-b",
            str(tmp_path),
            "--cpu",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert eval_result.returncode == 0, eval_result.stdout + "\n" + eval_result.stderr

    # Evaluation must not overwrite training counters.
    state_after_eval = json.loads((agent_dir / "state.json").read_text(encoding="utf-8"))
    assert state_after_eval["episodes_completed"] == 2
    assert state_after_eval["total_env_steps"] == 4


def test_saved_agent_settings_checks_and_legacy_eval_load(tmp_path, monkeypatch):
    favor_agent = _import_favor("favor_agent", monkeypatch)

    settings = {
        "num_clients": 4,
        "pca_components": 3,
        "hidden_units": 8,
        "discount": 0.9,
        "target_accuracy": 0.95,
        "dominant_share": 0.8,
        "partition_size": 20,
        "data_seed": 2,
        "replay_capacity": 16,
        "replay_batch_size": 4,
    }
    agent = favor_agent.FavorAgent(settings)
    save_dir = tmp_path / "agent"
    agent.save(save_dir)

    # Training with differing settings stops before round 1 and names the diffs.
    with pytest.raises(ValueError, match="discount.*target_accuracy.*agent_path"):
        favor_agent.FavorAgent.load(
            save_dir,
            training=True,
            expected={**settings, "discount": 0.8, "target_accuracy": 0.99},
        )

    # Eval allows a different target_accuracy and legacy state.json lacking new keys.
    state_path = save_dir / "state.json"
    legacy = json.loads(state_path.read_text(encoding="utf-8"))
    for key in ("target_accuracy", "dominant_share", "partition_size", "data_seed"):
        legacy["config"].pop(key, None)
    state_path.write_text(json.dumps(legacy), encoding="utf-8")

    eval_agent = favor_agent.FavorAgent.load(
        save_dir,
        training=False,
        expected={**settings, "target_accuracy": 0.99},
    )
    assert eval_agent.num_clients == 4

    with pytest.raises(ValueError, match="trained for 4 clients, not 5"):
        favor_agent.FavorAgent.load(
            save_dir, training=False, expected={**settings, "num_clients": 5}
        )


def test_startup_checks_and_train_script_guard(temp_config, monkeypatch):
    favor_agent = _import_favor("favor_agent", monkeypatch)
    favor_server = _import_favor("favor_server", monkeypatch)
    train_agent = _import_favor("train_agent", monkeypatch)

    with pytest.raises(ValueError, match="replay_batch_size"):
        favor_agent.FavorAgent(replay_capacity=4, replay_batch_size=8)

    assert train_agent.resolve_episodes({"server": {"favor": {"mode": "train"}}}, None) == 25
    with pytest.raises(ValueError, match="mode = 'train'"):
        train_agent.resolve_episodes({"server": {"favor": {"mode": "eval"}}}, None)

    def make_server(favor_overrides, *, server_overrides=None, alg_overrides=None):
        temp_config.clients.total_clients = 4
        temp_config.clients.per_round = 1
        temp_config.server.do_test = True
        temp_config.server.synchronous = True
        temp_config.server.disable_clients = False
        temp_config.algorithm.cross_silo = False
        temp_config.server.favor = {"selection": "favor", "mode": "train", **favor_overrides}
        for key, value in (server_overrides or {}).items():
            temp_config.server[key] = value
        for key, value in (alg_overrides or {}).items():
            temp_config.algorithm[key] = value
        return favor_server.Server()

    with pytest.raises(ValueError, match="synchronous"):
        make_server({}, server_overrides={"synchronous": False})
    with pytest.raises(ValueError, match="start clients itself"):
        make_server({}, server_overrides={"disable_clients": True})
    with pytest.raises(ValueError, match="cross-silo"):
        make_server({}, alg_overrides={"cross_silo": True})
    with pytest.raises(ValueError, match="server.do_test = true"):
        make_server({}, server_overrides={"do_test": False})

