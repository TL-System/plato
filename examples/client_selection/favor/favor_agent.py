"""Double DQN agent, PCA weight compressor and safetensors/JSON persistence."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

DEFAULT_SETTINGS: dict[str, Any] = {
    "num_clients": 100,
    "pca_components": 100,
    "hidden_units": 512,
    "reward_base": 64.0,
    "discount": 0.8,
    "lr": 3e-4,
    "target_update_steps": 200,
    "random_rounds": 100,
    "replay_capacity": 5000,
    "replay_batch_size": 64,
    "updates_per_round": 4,
    "seed": 1,
    "target_accuracy": 0.97,
    "dominant_share": 0.8,
    "partition_size": 600,
    "data_seed": 1,
}
_EVAL_KEYS = ("num_clients", "pca_components", "hidden_units", "reward_base", "discount")
_COUNTERS = (
    "total_env_steps",
    "train_steps",
    "episodes_completed",
    "target_endings",
    "limit_endings",
)


def _cast(key: str, value: Any) -> Any:
    if key == "target_accuracy":
        return None if value is None else float(value)
    if key == "dominant_share":
        return str(value) if isinstance(value, str) else float(value)
    return type(DEFAULT_SETTINGS[key])(value)


def normalize_settings(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return a canonical settings dict merged with defaults."""
    merged = {**DEFAULT_SETTINGS, **values}
    return {key: _cast(key, merged[key]) for key in DEFAULT_SETTINGS}


def settings_from_config(config: Any) -> dict[str, Any]:
    """Collect every setting that determines what a Favor agent learns."""
    favor = config.server.get("favor", {})
    return normalize_settings(
        {
            "num_clients": config.clients.total_clients,
            "seed": getattr(config.server, "random_seed", 1),
            "target_accuracy": config.trainer.get("target_accuracy"),
            "dominant_share": getattr(config.data, "dominant_share", 0.8),
            "partition_size": getattr(config.data, "partition_size", 600),
            "data_seed": getattr(config.data, "random_seed", 1),
            **{key: favor[key] for key in DEFAULT_SETTINGS if key in favor},
        }
    )


def compute_reward(accuracy: float, target: float, base: float = 64.0) -> float:
    """Return the Favor round reward: base^(accuracy - target) - 1."""
    return float(base ** (accuracy - target) - 1.0)


class QNetwork(nn.Module):
    """Two-layer MLP mapping compressed global and client weights to Q-values."""

    def __init__(
        self, state_dim: int, num_actions: int, hidden_dim: int = 512
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_actions)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(state)))


def ddqn_targets(
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    reached_target: torch.Tensor,
    online_net: nn.Module,
    target_net: nn.Module,
    discount: float,
) -> torch.Tensor:
    """Compute standard Double DQN targets, stopping bootstrapping at target."""
    with torch.no_grad():
        next_actions = online_net(next_states).argmax(dim=1, keepdim=True)
        next_values = target_net(next_states).gather(1, next_actions).squeeze(1)
        return torch.where(reached_target, rewards, rewards + discount * next_values)


@dataclass
class WeightPCA:
    """Linear PCA projection fitted once on the first-pass device weights."""

    mean: torch.Tensor
    components: torch.Tensor

    @classmethod
    def fit(cls, matrix: torch.Tensor, n_components: int) -> WeightPCA:
        """Fit top n_components principal directions using torch SVD."""
        data = matrix.detach().cpu().to(torch.float32)
        if data.ndim != 2 or data.shape[0] == 0:
            raise ValueError("PCA input must be a non-empty 2D weight matrix.")
        if not 1 <= n_components <= data.shape[1]:
            raise ValueError(
                f"n_components ({n_components}) must be between 1 and {data.shape[1]}."
            )

        mean = data.mean(dim=0)
        _, _, vh = torch.linalg.svd(data - mean, full_matrices=False)
        available = min(n_components, vh.shape[0])
        basis = vh[:available].clone()

        # Deterministic sign convention (matches sklearn's svd_flip).
        for row in range(available):
            if float(basis[row, int(torch.argmax(basis[row].abs()).item())]) < 0.0:
                basis[row].neg_()

        if available < n_components:
            padded = torch.zeros((n_components, data.shape[1]), dtype=torch.float32)
            padded[:available] = basis
            basis = padded

        return cls(mean=mean.contiguous(), components=basis.contiguous())

    def transform(self, vector: torch.Tensor) -> torch.Tensor:
        """Project a 1D weight vector onto the saved principal components."""
        return torch.matmul(
            vector.detach().cpu().to(torch.float32) - self.mean, self.components.T
        )


class ReplayBuffer:
    """Fixed-capacity ring buffer of (state, action, reward, next_state, done)."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("server.favor.replay_capacity must be positive.")
        self.capacity = capacity
        self.pos = 0
        self._items: list[tuple[torch.Tensor, int, float, torch.Tensor, bool]] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        done: bool,
    ) -> None:
        entry = (
            state.detach().cpu().to(torch.float32).clone(),
            int(action),
            float(reward),
            next_state.detach().cpu().to(torch.float32).clone(),
            bool(done),
        )
        if len(self._items) < self.capacity:
            self._items.append(entry)
        else:
            self._items[self.pos] = entry
        self.pos = (self.pos + 1) % self.capacity

    def _pack(self, rows: list[tuple[torch.Tensor, int, float, torch.Tensor, bool]]):
        states, actions, rewards, next_states, dones = zip(*rows, strict=True)
        return (
            torch.stack(states),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.stack(next_states),
            torch.tensor(dones, dtype=torch.bool),
        )

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = rng.choice(len(self._items), size=batch_size, replace=False)
        return self._pack([self._items[int(i)] for i in indices])

    def to_tensors(self) -> dict[str, torch.Tensor]:
        states, actions, rewards, next_states, dones = self._pack(self._items)
        return {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "next_states": next_states,
            "dones": dones.to(torch.uint8),
        }

    @classmethod
    def from_tensors(
        cls, tensors: dict[str, torch.Tensor], capacity: int, pos: int
    ) -> ReplayBuffer:
        buf = cls(capacity)
        count = min(int(tensors["states"].shape[0]), capacity)
        buf._items = [
            (
                tensors["states"][i].to(torch.float32).clone(),
                int(tensors["actions"][i].item()),
                float(tensors["rewards"][i].item()),
                tensors["next_states"][i].to(torch.float32).clone(),
                bool(tensors["dones"][i].item()),
            )
            for i in range(count)
        ]
        buf.pos = pos % capacity if count == capacity else count % capacity
        return buf


def _atomic_save_tensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp))
    os.replace(tmp, path)


def _atomic_save_json(payload: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class FavorAgent:
    """Double DQN agent for Favor client selection."""

    def __init__(
        self, settings: Mapping[str, Any] | None = None, **overrides: Any
    ) -> None:
        self.settings = normalize_settings({**(settings or {}), **overrides})
        cfg = self.settings
        if cfg["replay_batch_size"] > cfg["replay_capacity"]:
            raise ValueError(
                "server.favor.replay_batch_size must not exceed "
                "server.favor.replay_capacity."
            )

        self.num_clients: int = cfg["num_clients"]
        self.pca_components: int = cfg["pca_components"]
        self.reward_base: float = cfg["reward_base"]
        self.discount: float = cfg["discount"]
        self.state_dim = (self.num_clients + 1) * self.pca_components

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg["seed"])
            self.online_net = QNetwork(
                self.state_dim, self.num_clients, cfg["hidden_units"]
            )
            self.target_net = QNetwork(
                self.state_dim, self.num_clients, cfg["hidden_units"]
            )
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=cfg["lr"])
        self.replay = ReplayBuffer(cfg["replay_capacity"])
        self.pca: WeightPCA | None = None
        self._pca_dirty = False
        self.rng = np.random.default_rng(cfg["seed"])
        self.total_env_steps = 0
        self.train_steps = 0
        self.episodes_completed = 0
        self.target_endings = 0
        self.limit_endings = 0

    def set_pca(self, pca: WeightPCA) -> None:
        self.pca = pca
        self._pca_dirty = True

    def q_values(self, state: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.online_net(state.to(torch.float32).unsqueeze(0)).squeeze(0)

    def select_clients(
        self,
        state: torch.Tensor,
        available_client_ids: list[int],
        count: int,
        *,
        training: bool,
    ) -> list[int]:
        """Select clients: random warm-up + softmax in training, top-K in eval."""
        if not 1 <= count <= len(available_client_ids):
            raise ValueError(
                f"Cannot select {count} clients from {len(available_client_ids)}."
            )

        if training:
            probs = None
            if self.total_env_steps >= self.settings["random_rounds"]:
                avail_q = self.q_values(state)[
                    [cid - 1 for cid in available_client_ids]
                ].to(torch.float64)
                probs = torch.softmax(avail_q, dim=0).cpu().numpy()
                probs = probs / probs.sum()
            chosen = self.rng.choice(
                available_client_ids, size=count, replace=False, p=probs
            )
            return [int(cid) for cid in chosen.tolist()]

        values = self.q_values(state)
        return sorted(
            available_client_ids,
            key=lambda cid: (-float(values[cid - 1].item()), cid),
        )[:count]

    def observe(
        self,
        state: torch.Tensor,
        client_id: int,
        reward: float,
        next_state: torch.Tensor,
        reached_target: bool,
    ) -> float | None:
        """Record one transition and run Double DQN gradient steps when ready."""
        self.replay.add(state, client_id - 1, reward, next_state, reached_target)
        self.total_env_steps += 1
        cfg = self.settings
        if (
            self.total_env_steps < cfg["random_rounds"]
            or len(self.replay) < cfg["replay_batch_size"]
        ):
            return None

        total_loss = 0.0
        self.online_net.train()
        for _ in range(cfg["updates_per_round"]):
            states, actions, rewards, next_states, dones = self.replay.sample(
                cfg["replay_batch_size"], self.rng
            )
            targets = ddqn_targets(
                rewards, next_states, dones, self.online_net, self.target_net, self.discount
            )
            predicted = self.online_net(states).gather(1, actions[:, None]).squeeze(1)
            loss = F.mse_loss(predicted, targets)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss.item())
            self.train_steps += 1
            if self.train_steps % cfg["target_update_steps"] == 0:
                self.target_net.load_state_dict(self.online_net.state_dict())

        return total_loss / cfg["updates_per_round"]

    def save(self, directory: Path | str) -> None:
        """Persist networks, optimizer, replay buffer, PCA and RNG without pickle."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)

        pca_path = root / "pca.safetensors"
        if self.pca is not None and (self._pca_dirty or not pca_path.exists()):
            _atomic_save_tensors(
                {"mean": self.pca.mean, "components": self.pca.components}, pca_path
            )
            self._pca_dirty = False

        net_tensors: dict[str, torch.Tensor] = {
            **{f"online.{k}": v for k, v in self.online_net.state_dict().items()},
            **{f"target.{k}": v for k, v in self.target_net.state_dict().items()},
        }
        for name, param in self.online_net.named_parameters():
            if opt_state := self.optimizer.state.get(param):
                step = opt_state["step"]
                step_val = (
                    float(step.item()) if isinstance(step, torch.Tensor) else float(step)
                )
                net_tensors[f"opt_m.{name}"] = opt_state["exp_avg"]
                net_tensors[f"opt_v.{name}"] = opt_state["exp_avg_sq"]
                net_tensors[f"opt_step.{name}"] = torch.tensor(
                    [step_val], dtype=torch.float64
                )
        _atomic_save_tensors(net_tensors, root / "networks.safetensors")

        replay_path = root / "replay.safetensors"
        if len(self.replay) > 0:
            _atomic_save_tensors(self.replay.to_tensors(), replay_path)
        elif replay_path.exists():
            replay_path.unlink()

        metadata = {
            "version": 1,
            "config": dict(self.settings),
            **{name: getattr(self, name) for name in _COUNTERS},
            "replay_pos": self.replay.pos,
            "replay_size": len(self.replay),
            "has_pca": self.pca is not None,
            "rng_state": self.rng.bit_generator.state,
        }
        _atomic_save_json(metadata, root / "state.json")

    @classmethod
    def load(
        cls,
        directory: Path | str,
        *,
        training: bool = True,
        expected: Mapping[str, Any] | None = None,
    ) -> FavorAgent:
        """Restore an agent saved with save() using only safetensors and JSON."""
        root = Path(directory)
        state_path = root / "state.json"
        if not state_path.is_file():
            raise FileNotFoundError(
                f"No Favor agent found at {root}. Train one first with train_agent.py."
            )

        metadata = json.loads(state_path.read_text(encoding="utf-8"))
        saved = metadata["config"]

        if training:
            if expected is not None:
                want = normalize_settings(expected)
                diff = [
                    key
                    for key, value in want.items()
                    if key not in saved or _cast(key, saved[key]) != value
                ]
                if diff:
                    raise ValueError(
                        f"Saved agent at {root} differs in {', '.join(diff)}; "
                        "use another agent_path, or delete the folder."
                    )
            agent = cls(saved)
        else:
            if expected is not None and int(saved["num_clients"]) != int(
                expected["num_clients"]
            ):
                raise ValueError(
                    f"Saved agent at {root} was trained for {saved['num_clients']} "
                    f"clients, not {expected['num_clients']}."
                )
            agent = cls({k: saved[k] for k in _EVAL_KEYS if k in saved})

        net_tensors = load_file(str(root / "networks.safetensors"))
        for prefix, net in (("online.", agent.online_net), ("target.", agent.target_net)):
            net.load_state_dict(
                {k.removeprefix(prefix): v for k, v in net_tensors.items() if k.startswith(prefix)},
                strict=True,
            )

        if metadata.get("has_pca"):
            pca_tensors = load_file(str(root / "pca.safetensors"))
            agent.pca = WeightPCA(
                mean=pca_tensors["mean"], components=pca_tensors["components"]
            )
            agent._pca_dirty = False

        if training:
            for name, param in agent.online_net.named_parameters():
                if f"opt_m.{name}" in net_tensors:
                    agent.optimizer.state[param] = {
                        "step": net_tensors[f"opt_step.{name}"]
                        .squeeze(0)
                        .to(torch.float32),
                        "exp_avg": net_tensors[f"opt_m.{name}"].clone(),
                        "exp_avg_sq": net_tensors[f"opt_v.{name}"].clone(),
                    }
            replay_path = root / "replay.safetensors"
            if metadata.get("replay_size", 0) > 0 and replay_path.is_file():
                agent.replay = ReplayBuffer.from_tensors(
                    load_file(str(replay_path)),
                    capacity=agent.settings["replay_capacity"],
                    pos=int(metadata.get("replay_pos", 0)),
                )
            agent.rng.bit_generator.state = metadata["rng_state"]

        for name in _COUNTERS:
            setattr(agent, name, int(metadata[name]))
        return agent
