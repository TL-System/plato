"""Client selection strategies for K-Center and Favor."""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping
from types import SimpleNamespace

import torch
from favor_agent import FavorAgent, WeightPCA, compute_reward
from favor_model import flatten_weights

from plato.servers.strategies.base import ClientSelectionStrategy, ServerContext


def kcenter_clusters(
    weights_by_client: Mapping[int, torch.Tensor],
    num_clusters: int,
    rng: random.Random,
) -> list[list[int]]:
    """Cluster devices into num_clusters groups via greedy farthest-first K-Center."""
    client_ids = sorted(weights_by_client)
    num_points = len(client_ids)
    if not 1 <= num_clusters <= num_points:
        raise ValueError(
            f"num_clusters ({num_clusters}) must be between 1 and {num_points}."
        )

    points = torch.stack(
        [weights_by_client[cid].detach().cpu().to(torch.float32) for cid in client_ids]
    )
    min_dist = torch.full((num_points,), float("inf"), dtype=torch.float64)
    labels = torch.zeros(num_points, dtype=torch.int64)
    chosen: set[int] = set()
    center_idx = rng.randrange(num_points)

    for cluster in range(num_clusters):
        if cluster > 0:
            candidates = [i for i in range(num_points) if i not in chosen]
            center_idx = max(candidates, key=lambda i: float(min_dist[i].item()))
        chosen.add(center_idx)

        dists = torch.linalg.vector_norm(points - points[center_idx], dim=1).to(
            torch.float64
        )
        closer = dists < min_dist
        min_dist = torch.where(closer, dists, min_dist)
        labels = torch.where(closer, torch.full_like(labels, cluster), labels)
        min_dist[center_idx] = 0.0
        labels[center_idx] = cluster

    return [
        [client_ids[i] for i in range(num_points) if int(labels[i].item()) == cluster]
        for cluster in range(num_clusters)
    ]


class KCenterSelectionStrategy(ClientSelectionStrategy):
    """Paper Section II-B K-Center: cluster after first pass, sample one per group."""

    def __init__(self) -> None:
        super().__init__()
        self.groups: list[list[int]] = []

    def initialize_profiles(
        self,
        weights_by_client: Mapping[int, Mapping[str, torch.Tensor]],
        num_clusters: int,
        rng: random.Random,
    ) -> None:
        flat = {
            cid: flatten_weights(weights) for cid, weights in weights_by_client.items()
        }
        self.groups = kcenter_clusters(flat, num_clusters, rng)
        sizes = [len(group) for group in self.groups]
        logging.info("[K-Center] Formed %d groups with sizes %s.", len(sizes), sizes)

    def select_clients(
        self,
        clients_pool: list[int],
        clients_count: int,
        context: ServerContext,
    ) -> list[int]:
        if not self.groups:
            return list(clients_pool[:clients_count])

        available = set(clients_pool)
        selected: list[int] = []
        for group in self.groups:
            candidates = [cid for cid in group if cid in available]
            if candidates:
                selected.append(context.rng.choice(candidates))

        if len(selected) > clients_count:
            selected = context.rng.sample(selected, clients_count)
        elif len(selected) < clients_count:
            remaining = [cid for cid in clients_pool if cid not in selected]
            selected.extend(
                context.rng.sample(remaining, clients_count - len(selected))
            )

        logging.info("[K-Center] Selected clients: %s", selected)
        return selected


class FavorSelectionStrategy(ClientSelectionStrategy):
    """Favor DDQN client selection with PCA-compressed weight states."""

    def __init__(self, agent: FavorAgent, *, training: bool) -> None:
        super().__init__()
        self.agent = agent
        self.training = training
        self.state_matrix: torch.Tensor | None = None
        self.last_state: torch.Tensor | None = None
        self.last_selected: list[int] = []
        self.episode_return = 0.0
        self.episode_discount = 1.0
        self.episode_steps = 0
        self.selected_history: list[list[int]] = []

    def initialize_profiles(
        self,
        global_weights: Mapping[str, torch.Tensor],
        client_weights_by_id: Mapping[int, Mapping[str, torch.Tensor]],
    ) -> None:
        """Fit PCA once if needed and build the initial compressed state s_0."""
        num_clients = self.agent.num_clients
        client_ids = list(range(1, num_clients + 1))
        flat_clients = {
            cid: flatten_weights(client_weights_by_id[cid]) for cid in client_ids
        }

        if self.agent.pca is None:
            matrix = torch.stack([flat_clients[cid] for cid in client_ids])
            self.agent.set_pca(WeightPCA.fit(matrix, self.agent.pca_components))
            logging.info(
                "[Favor] Fitted PCA on %d device weight vectors (%d -> %d).",
                num_clients,
                matrix.shape[1],
                self.agent.pca_components,
            )

        pca = self.agent.pca
        assert pca is not None
        state_matrix = torch.zeros(
            (num_clients + 1, self.agent.pca_components), dtype=torch.float32
        )
        state_matrix[0] = pca.transform(flatten_weights(global_weights))
        for cid in client_ids:
            state_matrix[cid] = pca.transform(flat_clients[cid])

        self.state_matrix = state_matrix
        self.last_state = None
        self.last_selected = []
        self.episode_return = 0.0
        self.episode_discount = 1.0
        self.episode_steps = 0
        self.selected_history = []

    def current_state(self) -> torch.Tensor:
        if self.state_matrix is None:
            raise RuntimeError("Favor state has not been initialized.")
        return self.state_matrix.reshape(-1).clone()

    def select_clients(
        self,
        clients_pool: list[int],
        clients_count: int,
        context: ServerContext,
    ) -> list[int]:
        if self.state_matrix is None:
            return list(clients_pool[:clients_count])

        state = self.current_state()
        selected = self.agent.select_clients(
            state, clients_pool, clients_count, training=self.training
        )
        self.last_state = state
        self.last_selected = list(selected)
        self.selected_history.append(list(selected))
        logging.info("[Favor] Selected clients: %s", selected)
        return selected

    def record_round_outcome(
        self,
        updates: list[SimpleNamespace],
        global_weights: Mapping[str, torch.Tensor],
        accuracy: float,
        target: float,
        reached_target: bool,
    ) -> tuple[float, float | None]:
        """Update global + participating device rows, compute reward and train DDQN."""
        if self.state_matrix is None or self.agent.pca is None:
            raise RuntimeError("Favor state and PCA must be initialized.")

        pca = self.agent.pca
        self.state_matrix[0] = pca.transform(flatten_weights(global_weights))
        for update in updates:
            self.state_matrix[update.client_id] = pca.transform(
                flatten_weights(update.payload)
            )

        next_state = self.current_state()
        reward = compute_reward(accuracy, target, self.agent.reward_base)
        self.episode_return += self.episode_discount * reward
        self.episode_discount *= self.agent.discount
        self.episode_steps += 1

        loss = None
        if (
            self.training
            and self.last_state is not None
            and len(self.last_selected) == 1
        ):
            loss = self.agent.observe(
                self.last_state,
                self.last_selected[0],
                reward,
                next_state,
                reached_target,
            )

        return reward, loss
