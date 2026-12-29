"""
Polaris client selection strategy.
"""

from __future__ import annotations

import logging
import random
from types import SimpleNamespace

import numpy as np
from cvxopt import matrix, solvers, spdiag

from plato.config import Config
from plato.servers.strategies.base import ClientSelectionStrategy, ServerContext


class PolarisSelectionStrategy(ClientSelectionStrategy):
    """Optimise sampling probabilities using the Polaris objective."""

    def __init__(self, beta: float = 1.0, staleness_weight: float = 1.0):
        super().__init__()
        self.beta = beta
        self.staleness_weight = staleness_weight
        self.total_clients = 0
        self.local_gradient_bounds: np.ndarray | None = None
        self.local_stalenesses: np.ndarray | None = None
        self.aggregation_weights: np.ndarray | None = None

    def setup(self, context: ServerContext) -> None:
        """Initialise Polaris selection state."""
        try:
            server_cfg = Config().server
            if hasattr(server_cfg, "polaris_beta"):
                self.beta = server_cfg.polaris_beta
            if hasattr(server_cfg, "polaris_staleness_weight"):
                self.staleness_weight = server_cfg.polaris_staleness_weight
        except ValueError:
            pass

        self.total_clients = context.total_clients
        polaris_state = context.state.setdefault("polaris", {})

        polaris_state.setdefault(
            "local_gradient_bounds",
            np.full(self.total_clients, 0.5, dtype=float),
        )
        polaris_state.setdefault(
            "local_stalenesses",
            np.ones(self.total_clients, dtype=float),
        )
        polaris_state.setdefault(
            "aggregation_weights",
            np.full(self.total_clients, 1.0 / max(1, self.total_clients), dtype=float),
        )

        self.local_gradient_bounds = polaris_state["local_gradient_bounds"]
        self.local_stalenesses = polaris_state["local_stalenesses"]
        self.aggregation_weights = polaris_state["aggregation_weights"]

    def select_clients(
        self,
        clients_pool: list[int],
        clients_count: int,
        context: ServerContext,
    ) -> list[int]:
        """Sample clients according to the optimised probability distribution."""
        assert clients_count <= len(clients_pool)

        polaris_state = context.state["polaris"]
        self.local_gradient_bounds = polaris_state.get("local_gradient_bounds")
        self.local_stalenesses = polaris_state.get("local_stalenesses")
        self.aggregation_weights = polaris_state.get("aggregation_weights")

        if (
            self.local_gradient_bounds is None
            or self.local_stalenesses is None
            or self.aggregation_weights is None
        ):
            raise RuntimeError("PolarisSelection: required state arrays are missing.")

        probabilities = self._calculate_selection_probability(clients_pool)

        prng_state = context.state.get("prng_state")
        if prng_state:
            random.setstate(prng_state)

        rng = np.random.default_rng(random.getrandbits(64))
        selected_clients = rng.choice(
            clients_pool, clients_count, replace=False, p=probabilities
        ).tolist()

        context.state["prng_state"] = random.getstate()

        logging.info("[Server] Polaris selected clients: %s", selected_clients)
        return selected_clients

    def on_reports_received(
        self, updates: list[SimpleNamespace], context: ServerContext
    ) -> None:
        """Update staleness and aggregation weights from received reports."""
        if not updates:
            return

        polaris_state = context.state["polaris"]
        self.local_stalenesses = polaris_state["local_stalenesses"]
        self.aggregation_weights = polaris_state["aggregation_weights"]

        total_samples = sum(update.report.num_samples for update in updates)
        for update in updates:
            client_index = update.client_id - 1
            staleness = getattr(update, "staleness", 0.0)
            # In Eq. 5 a fresh update has tau = 1. Plato counts rounds late.
            self.local_stalenesses[client_index] = staleness + 1

            if total_samples > 0:
                self.aggregation_weights[client_index] = (
                    update.report.num_samples / total_samples
                )

    def _calculate_selection_probability(self, clients_pool: list[int]) -> np.ndarray:
        """Minimise P4 (Eq. 23) directly over positive probabilities summing to one."""
        if (
            self.aggregation_weights is None
            or self.local_gradient_bounds is None
            or self.local_stalenesses is None
        ):
            raise RuntimeError("PolarisSelection: state arrays must be initialised.")

        indices = np.asarray(clients_pool) - 1
        n = len(indices)
        p = self.aggregation_weights[indices]
        g = self.local_gradient_bounds[indices]
        tau = self.local_stalenesses[indices]
        f1 = self.beta * p**2 * g**2
        f2 = self.staleness_weight * p**2 * tau * g

        def objective(x=None, z=None):
            if x is None:
                return 0, matrix(1.0 / n, (n, 1))
            q = np.asarray(x).ravel()
            if np.any(q <= 0):
                return None
            value = matrix(float(np.sum(f1 / q + f2 * q)))
            gradient = matrix(f2 - f1 / q**2, (1, n))
            if z is None:
                return value, gradient
            hessian = spdiag(matrix(2 * z[0] * f1 / q**3))
            return value, gradient, hessian

        solution = solvers.cp(objective, A=matrix(1.0, (1, n)), b=matrix(1.0))
        if solution["status"] != "optimal":
            raise RuntimeError("Polaris could not determine sampling probabilities.")
        probabilities = np.asarray(solution["x"]).ravel()
        return probabilities / probabilities.sum()
