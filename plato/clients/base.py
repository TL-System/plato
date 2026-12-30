"""
The base class for all federated learning clients on edge devices or edge servers.
"""

import contextlib
import os
from typing import Any

import numpy as np

from plato.callbacks.client import LogProgressCallback
from plato.callbacks.handler import CallbackHandler
from plato.clients import strategies
from plato.clients.composable import ComposableClient
from plato.clients.transport import use_file_transport
from plato.config import Config
from plato.utils.checkpoint_paths import snapshot_details


class Client(strategies.ClientContext):
    """A basic federated learning client, and the context of its strategies."""

    def __init__(self, callbacks=None) -> None:
        super().__init__()
        self.client_id = Config().args.id
        self.comm_simulation = use_file_transport()

        if (
            getattr(Config().algorithm, "cross_silo", False)
            and not Config().is_edge_server()
        ):
            assert hasattr(Config().algorithm, "total_silos")

        # Starting from the default client callback class, add all supplied server callbacks
        self.callbacks = [LogProgressCallback]
        if callbacks is not None:
            self.callbacks.extend(callbacks)
        self.callback_handler = CallbackHandler(self.callbacks)

        self._composable: ComposableClient | None = None

    def _require_composable(self) -> ComposableClient:
        """Return the composable runtime, ensuring it is configured."""
        if self._composable is None:
            raise RuntimeError(
                "Composable client runtime has not been configured. "
                "Call `configure_strategies()` in the client constructor."
            )
        return self._composable

    def require_trainer(self) -> Any:
        """Return the trainer instance, ensuring it is configured."""
        if self.trainer is None:
            raise RuntimeError(
                "Trainer has not been configured for this client. "
                "Ensure `configure()` has been called successfully."
            )
        return self.trainer

    def configure_strategies(
        self,
        *,
        lifecycle_strategy: strategies.LifecycleStrategy | None = None,
        payload_strategy: strategies.PayloadStrategy | None = None,
        training_strategy: strategies.TrainingStrategy | None = None,
        reporting_strategy: strategies.ReportingStrategy | None = None,
        communication_strategy: strategies.CommunicationStrategy | None = None,
    ) -> None:
        """Build the runtime once, after a base client has prepared its fields."""
        if self._composable is not None:
            raise RuntimeError("Client strategies are already configured.")

        if lifecycle_strategy is None:
            lifecycle_strategy = strategies.DefaultLifecycleStrategy()
        if payload_strategy is None:
            payload_strategy = strategies.DefaultPayloadStrategy()
        if training_strategy is None:
            training_strategy = strategies.DefaultTrainingStrategy()
        if reporting_strategy is None:
            reporting_strategy = strategies.DefaultReportingStrategy()
        if communication_strategy is None:
            communication_strategy = strategies.DefaultCommunicationStrategy()

        self.lifecycle_strategy = lifecycle_strategy
        self.payload_strategy = payload_strategy
        self.training_strategy = training_strategy
        self.reporting_strategy = reporting_strategy
        self.communication_strategy = communication_strategy

        self._composable = ComposableClient(self)

    async def start_client(self) -> None:
        """Startup function for a client."""
        await self._require_composable().start_client()

    def get_edge_server_id(self) -> int:
        """Returns the edge server id of the client in cross-silo FL."""
        if getattr(Config().server, "disable_clients", False):
            launched_client_num = Config().clients.total_clients
        elif hasattr(Config().trainer, "max_concurrency"):
            launched_client_num = min(
                Config().trainer.max_concurrency
                * max(1, Config().gpu_count())
                * Config().algorithm.total_silos,
                Config().clients.per_round,
            )
        else:
            launched_client_num = Config().clients.per_round

        edges_launched_clients = [
            len(i)
            for i in np.array_split(
                np.arange(launched_client_num), Config().algorithm.total_silos
            )
        ]

        total = 0
        for i, count in enumerate(edges_launched_clients):
            total += count
            if self.client_id <= total:
                return i + 1 + Config().clients.total_clients
        raise ValueError(f"No edge server serves client #{self.client_id}.")

    def _clear_checkpoint_files(self):
        """Delete all the temporary checkpoint files created by the client."""
        model_path = Config().params["model_path"]
        if not os.path.isdir(model_path):
            return
        for filename in os.listdir(model_path):
            details = snapshot_details(filename)
            if details is not None and details[0] == self.client_id:
                file_path = os.path.join(model_path, filename)
                if not os.path.isdir(file_path):
                    # Another worker may be clearing the same client's files.
                    with contextlib.suppress(FileNotFoundError):
                        os.remove(file_path)

    def add_callbacks(self, callbacks):
        """Adds a list of callbacks to the client callback handler."""
        self.callback_handler.add_callbacks(callbacks)
        if self._composable is not None:
            self._composable.check_early_answers()

    def configure(self) -> None:
        """Prepare this client for training with its lifecycle strategy."""
        self.lifecycle_strategy.configure(self)
