"""Select a group from the fixed contacts and the history of completed rounds."""

import logging
from types import SimpleNamespace

import torch
from favor2_agent import Agent, features, layer_features, normalize_contact
from favor2_client import snapshot
from torch import Tensor, nn

from plato.servers.strategies.base import ClientSelectionStrategy, ServerContext


class Favor2SelectionStrategy(ClientSelectionStrategy):
    """Keep one row per logical client, in client ID order."""

    def __init__(self, agent: Agent, layer: nn.Linear, devices: int) -> None:
        self.agent = agent
        self.layer = layer
        self.start = snapshot(layer).float()[None]
        self.contact: Tensor | None = None
        self.last = torch.full((1, devices), -1.0)
        self.counts = torch.zeros_like(self.last)

    def initialize(self, updates: list[SimpleNamespace]) -> None:
        """Restore the layer after each contact without updating the global model."""
        changes = {update.client_id: update.payload for update in updates}
        delta = torch.stack([changes[i + 1] for i in range(self.last.size(1))])
        if delta.shape[1:] != self.start.shape[1:] or not delta.isfinite().all():
            raise ValueError("Invalid Favor 2 first contact. Expected a layer delta.")
        contact = layer_features(
            self.start + delta,
            self.start,
            self.layer.out_features,
            bias=self.layer.bias is not None,
        )
        self.contact = normalize_contact(contact[None])

    def select_clients(
        self, clients_pool: list[int], clients_count: int, context: ServerContext
    ) -> list[int]:
        if self.contact is None:
            return clients_pool[:clients_count]
        state = features(
            self.contact,
            snapshot(self.layer).float()[None],
            self.start,
            self.last,
            self.counts,
            context.current_round - 1,
            clients_count,
            bias=self.layer.bias is not None,
        )
        rows = torch.tensor(clients_pool) - 1
        picks = self.agent.pick(state[:, rows], clients_count)[0, 0]
        selected = [clients_pool[i] for i in picks.tolist()]
        logging.info("[Favor 2] Selected clients: %s", selected)
        return selected

    def on_reports_received(
        self, updates: list[SimpleNamespace], context: ServerContext
    ) -> None:
        rows = [update.client_id - 1 for update in updates]
        self.last[0, rows] = context.current_round
        self.counts[0, rows] += 1
