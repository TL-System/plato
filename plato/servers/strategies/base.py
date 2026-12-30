"""
Base strategy interfaces for composable server architecture.

This module defines the core strategy interfaces and ServerContext for
the composition-based server design. Instead of using inheritance to extend
server functionality, strategies are injected as dependencies.

Example:
    >>> from plato.servers import fedavg
    >>> from plato.servers.strategies.aggregation import FedNovaAggregationStrategy
    >>>
    >>> server = fedavg.Server(
    ...     aggregation_strategy=FedNovaAggregationStrategy()
    ... )
"""

import random
from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import Any, Dict, List, Optional


def visit_time(report: SimpleNamespace) -> float:
    """Seconds from the start of an assignment until its reply is ready."""
    return report.training_time + report.processing_time + report.comm_time


class ServerContext:
    """
    Shared context passed between server strategies during federated learning.

    The ServerContext acts as a data container that allows strategies to:
    - Access common server state (trainer, algorithm, etc.)
    - Share data between strategies via the `state` dictionary
    - Communicate information across training lifecycle

    Attributes:
        server: Reference to the server instance
        trainer: The server's trainer instance
        algorithm: The aggregation algorithm instance
        current_round: Current federated learning round number
        total_clients: Total number of clients in the system
        clients_per_round: Number of clients selected per round
        updates: List of client update objects in current round
        rng: Random generator of the client selection, seeded by server.random_seed
        state: Dictionary for strategies to share arbitrary state data

    Example:
        >>> context = ServerContext()
        >>> context.server = server_instance
        >>> context.trainer = trainer_instance
        >>> context.state['custom_data'] = some_value
    """

    def __init__(self):
        """Initialize server context with default values."""
        self.server = None
        self.trainer = None
        self.algorithm = None
        self.current_round: int = 0
        self.total_clients: int = 0
        self.clients_per_round: int = 0
        self.updates: list[SimpleNamespace] = []
        self.rng = random.Random()
        self.state: dict[str, Any] = {}

    def __repr__(self) -> str:
        """Return string representation of context."""
        return (
            f"ServerContext(round={self.current_round}, "
            f"clients={self.clients_per_round}/{self.total_clients})"
        )


class ServerStrategy(ABC):
    """
    Base class for all server strategies.

    Strategies can implement setup to initialize their state.

    The strategy pattern allows algorithms to be swapped at runtime
    without changing the server implementation.
    """

    def setup(self, context: ServerContext) -> None:
        """
        Called once during server initialization.

        Use this method to:
        - Initialize strategy state
        - Access server configuration
        - Allocate resources
        - Load saved state from disk

        Args:
            context: Server context with references to server, trainer, etc.
        """
        pass


class AggregationStrategy(ServerStrategy):
    """Implement aggregate_weights or aggregate_deltas to combine client updates."""

    async def aggregate_weights(
        self,
        updates: list[SimpleNamespace],
        baseline_weights: dict,
        weights_received: list[dict],
        context: ServerContext,
    ) -> dict | None:
        """Return the new global weights, or None to aggregate deltas instead."""
        return None

    async def aggregate_deltas(
        self,
        updates: list[SimpleNamespace],
        deltas_received: list[Any],
        context: ServerContext,
    ) -> Any:
        """Combine differences from the baseline, in the order of the reports."""
        raise NotImplementedError(
            f"{type(self).__name__}.aggregate_weights returned None "
            "without an aggregate_deltas implementation."
        )


class ClientSelectionStrategy(ServerStrategy):
    """
    Strategy interface for selecting clients in each round.

    Implement this interface to customize client selection behavior:
    - Random selection (uniform sampling)
    - Oort utility-based selection
    - AFL (Active Federated Learning)
    - Power-of-choice
    - Custom selection algorithms

    Example:
        >>> class MySelectionStrategy(ClientSelectionStrategy):
        ...     def select_clients(self, clients_pool, clients_count, context):
        ...         # Select clients with highest IDs
        ...         return sorted(clients_pool)[-clients_count:]
    """

    @abstractmethod
    def select_clients(
        self,
        clients_pool: list[int],
        clients_count: int,
        context: ServerContext,
    ) -> list[int]:
        """
        Select a subset of clients for the current round.

        Args:
            clients_pool: List of available client IDs
            clients_count: Number of clients to select
            context: Server context with round information and state

        Returns:
            List of selected client IDs

        Note:
            - Draw from context.rng, so that server.random_seed repeats the selection
            - Store any selection state in context.state for future rounds
            - The method should not modify clients_pool

        Example:
            >>> def select_clients(self, clients_pool, clients_count, context):
            ...     return context.rng.sample(clients_pool, clients_count)
        """
        pass

    def on_clients_selected(
        self, selected_clients: list[int], context: ServerContext
    ) -> None:
        """
        Hook called after clients are selected.

        Use this to:
        - Log selection information
        - Update selection statistics
        - Prepare state for selected clients

        Args:
            selected_clients: List of client IDs that were selected
            context: Server context
        """
        pass

    def on_reports_received(
        self, updates: list[SimpleNamespace], context: ServerContext
    ) -> None:
        """
        Hook called after receiving client reports, before aggregation.

        Use this to:
        - Update client utilities/valuations
        - Collect performance metrics
        - Adjust selection parameters

        Args:
            updates: List of client update objects with reports
            context: Server context

        Example:
            >>> def on_reports_received(self, updates, context):
            ...     for update in updates:
            ...         # Update utility based on loss improvement
            ...         client_id = update.client_id
            ...         utility = update.report.loss_improvement
            ...         self.client_utilities[client_id] = utility
        """
        pass
