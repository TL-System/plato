"""
Random client selection strategy.
"""

from __future__ import annotations

import logging
from typing import List

from plato.servers.strategies.base import ClientSelectionStrategy, ServerContext


class RandomSelectionStrategy(ClientSelectionStrategy):
    """Select clients uniformly at random from the available pool."""

    def select_clients(
        self,
        clients_pool: list[int],
        clients_count: int,
        context: ServerContext,
    ) -> list[int]:
        assert clients_count <= len(clients_pool), (
            f"Cannot select {clients_count} clients from pool of {len(clients_pool)}"
        )

        selected_clients = context.rng.sample(clients_pool, clients_count)
        logging.info("[Server] Selected clients: %s", selected_clients)
        return selected_clients
