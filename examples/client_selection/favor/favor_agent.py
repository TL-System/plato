"""Double DQN agent, PCA weight compressor and safetensors/JSON persistence."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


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
        return torch.where(
            reached_target,
            rewards,
            rewards + discount * next_values,
        )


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
        if n_components <= 0 or n_components > data.shape[1]:
            raise ValueError(
                f"n_components ({n_components}) must be between 1 and {data.shape[1]}."
            )

        mean = data.mean(dim=0)
        centered = data - mean
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        available = min(n_components, vh.shape[0])
        basis = vh[:available].clone()

        # Deterministic sign convention (matches sklearn's svd_flip).
        for row in range(available):
            max_col = int(torch.argmax(basis[row].abs()).item())
            if float(basis[row, max_col].item()) < 0.0:
                basis[row].neg_()

        if available < n_components:
            padded = torch.zeros((n_components, data.shape[1]), dtype=torch.float32)
            padded[:available] = basis
            basis = padded

        return cls(mean=mean.contiguous(), components=basis.contiguous())

    def transform(self, vector: torch.Tensor) -> torch.Tensor:
        """Project a 1D weight vector onto the saved principal components."""
        centered = vector.detach().cpu().to(torch.float32) - self.mean
        return torch.matmul(centered, self.components.T)


class ReplayBuffer:
    """Fixed-capacity ring buffer of (state, action, reward, next_state, done)."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("replay_capacity must be positive.")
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

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = rng.choice(len(self._items), size=batch_size, replace=False)
        batch = [self._items[int(i)] for i in indices]
        states = torch.stack([row[0] for row in batch])
        actions = torch.tensor([row[1] for row in batch], dtype=torch.int64)
        rewards = torch.tensor([row[2] for row in batch], dtype=torch.float32)
        next_states = torch.stack([row[3] for row in batch])
        dones = torch.tensor([row[4] for row in batch], dtype=torch.bool)
        return states, actions, rewards, next_states, dones

    def to_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "states": torch.stack([row[0] for row in self._items]).contiguous(),
            "actions": torch.tensor(
                [row[1] for row in self._items], dtype=torch.int64
            ).contiguous(),
            "rewards": torch.tensor(
                [row[2] for row in self._items], dtype=torch.float32
            ).contiguous(),
            "next_states": torch.stack([row[3] for row in self._items]).contiguous(),
            "dones": torch.tensor(
                [row[4] for row in self._items], dtype=torch.uint8
            ).contiguous(),
        }

    @classmethod
    def from_tensors(
        cls, tensors: dict[str, torch.Tensor], capacity: int, pos: int
    ) -> ReplayBuffer:
        buf = cls(capacity)
        states = tensors["states"].to(torch.float32)
        actions = tensors["actions"].to(torch.int64)
        rewards = tensors["rewards"].to(torch.float32)
        next_states = tensors["next_states"].to(torch.float32)
        dones = tensors["dones"].to(torch.bool)
        count = min(int(states.shape[0]), capacity)
        for index in range(count):
            buf._items.append(
                (
                    states[index].clone(),
                    int(actions[index].item()),
                    float(rewards[index].item()),
                    next_states[index].clone(),
                    bool(dones[index].item()),
                )
            )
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
        self,
        *,
        num_clients: int = 100,
        pca_components: int = 100,
        hidden_units: int = 512,
        reward_base: float = 64.0,
        discount: float = 0.99,
        lr: float = 1e-4,
        target_update_steps: int = 100,
        random_rounds: int = 50,
        replay_capacity: int = 2000,
        replay_batch_size: int = 32,
        updates_per_round: int = 1,
        seed: int = 1,
    ) -> None:
        self.num_clients = num_clients
        self.pca_components = pca_components
        self.hidden_units = hidden_units
        self.reward_base = reward_base
        self.discount = discount
        self.lr = lr
        self.target_update_steps = target_update_steps
        self.random_rounds = random_rounds
        self.replay_capacity = replay_capacity
        self.replay_batch_size = replay_batch_size
        self.updates_per_round = updates_per_round
        self.seed = seed

        self.state_dim = (num_clients + 1) * pca_components
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.online_net = QNetwork(self.state_dim, num_clients, hidden_units)
            self.target_net = QNetwork(self.state_dim, num_clients, hidden_units)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(replay_capacity)
        self.pca: WeightPCA | None = None
        self._pca_dirty = False

        self.rng = np.random.default_rng(seed)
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
            if self.total_env_steps < self.random_rounds:
                chosen = self.rng.choice(
                    available_client_ids, size=count, replace=False
                )
                return [int(cid) for cid in chosen.tolist()]

            values = self.q_values(state)
            action_indices = [cid - 1 for cid in available_client_ids]
            avail_q = values[action_indices].to(torch.float64)
            probs = torch.softmax(avail_q, dim=0).cpu().numpy()
            probs = probs / probs.sum()
            chosen = self.rng.choice(
                available_client_ids, size=count, replace=False, p=probs
            )
            return [int(cid) for cid in chosen.tolist()]

        values = self.q_values(state)
        ranked = sorted(
            available_client_ids,
            key=lambda cid: (-float(values[cid - 1].item()), cid),
        )
        return ranked[:count]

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

        if (
            self.total_env_steps < self.random_rounds
            or len(self.replay) < self.replay_batch_size
        ):
            return None

        total_loss = 0.0
        self.online_net.train()
        for _ in range(self.updates_per_round):
            states, actions, rewards, next_states, dones = self.replay.sample(
                self.replay_batch_size, self.rng
            )
            targets = ddqn_targets(
                rewards,
                next_states,
                dones,
                self.online_net,
                self.target_net,
                self.discount,
            )
            predicted = (
                self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            )
            loss = F.mse_loss(predicted, targets)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss.item())

            self.train_steps += 1
            if self.train_steps % self.target_update_steps == 0:
                self.target_net.load_state_dict(self.online_net.state_dict())

        return total_loss / self.updates_per_round

    def save(self, directory: Path | str) -> None:
        """Persist networks, optimizer, replay buffer, PCA and RNG without pickle."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)

        pca_path = root / "pca.safetensors"
        if self.pca is not None and (self._pca_dirty or not pca_path.exists()):
            _atomic_save_tensors(
                {"mean": self.pca.mean, "components": self.pca.components},
                pca_path,
            )
            self._pca_dirty = False

        net_tensors: dict[str, torch.Tensor] = {}
        for name, tensor in self.online_net.state_dict().items():
            net_tensors[f"online.{name}"] = tensor
        for name, tensor in self.target_net.state_dict().items():
            net_tensors[f"target.{name}"] = tensor
        for name, param in self.online_net.named_parameters():
            opt_state = self.optimizer.state.get(param)
            if opt_state:
                net_tensors[f"opt_m.{name}"] = opt_state["exp_avg"]
                net_tensors[f"opt_v.{name}"] = opt_state["exp_avg_sq"]
                step = opt_state["step"]
                step_val = (
                    float(step.item()) if isinstance(step, torch.Tensor) else float(step)
                )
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
            "config": {
                "num_clients": self.num_clients,
                "pca_components": self.pca_components,
                "hidden_units": self.hidden_units,
                "reward_base": self.reward_base,
                "discount": self.discount,
                "lr": self.lr,
                "target_update_steps": self.target_update_steps,
                "random_rounds": self.random_rounds,
                "replay_capacity": self.replay_capacity,
                "replay_batch_size": self.replay_batch_size,
                "updates_per_round": self.updates_per_round,
                "seed": self.seed,
            },
            "total_env_steps": self.total_env_steps,
            "train_steps": self.train_steps,
            "episodes_completed": self.episodes_completed,
            "target_endings": self.target_endings,
            "limit_endings": self.limit_endings,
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
        load_replay: bool = True,
    ) -> FavorAgent:
        """Restore an agent saved with save() using only safetensors and JSON."""
        root = Path(directory)
        state_path = root / "state.json"
        if not state_path.is_file():
            raise FileNotFoundError(
                f"No Favor agent found at {root}. Train one first with train_agent.py."
            )

        metadata = json.loads(state_path.read_text(encoding="utf-8"))
        cfg = metadata["config"]
        agent = cls(
            num_clients=int(cfg["num_clients"]),
            pca_components=int(cfg["pca_components"]),
            hidden_units=int(cfg["hidden_units"]),
            reward_base=float(cfg["reward_base"]),
            discount=float(cfg["discount"]),
            lr=float(cfg["lr"]),
            target_update_steps=int(cfg["target_update_steps"]),
            random_rounds=int(cfg["random_rounds"]),
            replay_capacity=int(cfg["replay_capacity"]),
            replay_batch_size=int(cfg["replay_batch_size"]),
            updates_per_round=int(cfg["updates_per_round"]),
            seed=int(cfg["seed"]),
        )

        net_tensors = load_file(str(root / "networks.safetensors"))
        online_state = {
            k.removeprefix("online."): v
            for k, v in net_tensors.items()
            if k.startswith("online.")
        }
        target_state = {
            k.removeprefix("target."): v
            for k, v in net_tensors.items()
            if k.startswith("target.")
        }
        agent.online_net.load_state_dict(online_state, strict=True)
        agent.target_net.load_state_dict(target_state, strict=True)

        for name, param in agent.online_net.named_parameters():
            m_key = f"opt_m.{name}"
            if m_key in net_tensors:
                step_tensor = net_tensors[f"opt_step.{name}"].squeeze(0)
                agent.optimizer.state[param] = {
                    "step": step_tensor.to(torch.float32),
                    "exp_avg": net_tensors[m_key].clone(),
                    "exp_avg_sq": net_tensors[f"opt_v.{name}"].clone(),
                }

        if metadata.get("has_pca"):
            pca_tensors = load_file(str(root / "pca.safetensors"))
            agent.pca = WeightPCA(
                mean=pca_tensors["mean"],
                components=pca_tensors["components"],
            )
            agent._pca_dirty = False

        replay_path = root / "replay.safetensors"
        if load_replay and metadata.get("replay_size", 0) > 0 and replay_path.is_file():
            agent.replay = ReplayBuffer.from_tensors(
                load_file(str(replay_path)),
                capacity=agent.replay_capacity,
                pos=int(metadata.get("replay_pos", 0)),
            )

        agent.total_env_steps = int(metadata["total_env_steps"])
        agent.train_steps = int(metadata["train_steps"])
        agent.episodes_completed = int(metadata["episodes_completed"])
        agent.target_endings = int(metadata["target_endings"])
        agent.limit_endings = int(metadata["limit_endings"])
        agent.rng.bit_generator.state = metadata["rng_state"]
        return agent
