"""
The base class for all federated learning clients on edge devices or edge servers.
"""

import contextlib
import os
from abc import abstractmethod
from collections.abc import Iterable
from typing import Any

import numpy as np

from plato.callbacks.client import LogProgressCallback
from plato.callbacks.handler import CallbackHandler
from plato.clients import strategies
from plato.clients.composable import ComposableClient
from plato.clients.transport import use_file_transport
from plato.config import Config
from plato.utils.checkpoint_paths import snapshot_details


class Client:
    """A basic federated learning client."""

    def __init__(self, callbacks=None) -> None:
        self.client_id = Config().args.id
        self.current_round = 0
        self.sio = None
        self.chunks = []
        self.server_payload = None
        self.s3_client = None
        self.outbound_processor = None
        self.inbound_processor = None
        self.payload = None
        self.report = None

        self.processing_time = 0

        self.comm_simulation = use_file_transport()

        if (
            getattr(Config().algorithm, "cross_silo", False)
            and not Config().is_edge_server()
        ):
            self.edge_server_id = None

            assert hasattr(Config().algorithm, "total_silos")

        # Starting from the default client callback class, add all supplied server callbacks
        self.callbacks = [LogProgressCallback]
        if callbacks is not None:
            self.callbacks.extend(callbacks)
        self.callback_handler = CallbackHandler(self.callbacks)

        # The strategies share this context with the client
        self._context = strategies.ClientContext()
        self._context.owner = self
        self._context.client_id = self.client_id
        self._context.current_round = self.current_round
        self._context.comm_simulation = self.comm_simulation
        self._context.chunks = self.chunks
        self._context.callback_handler = self.callback_handler
        self._context.server_payload = self.server_payload
        self._context.processing_time = self.processing_time

        self._composable: ComposableClient | None = None

    def __repr__(self):
        return f"Client #{self.client_id}"

    def __getattr__(self, name: str) -> Any:
        """Allow dynamic attributes injected by client strategies."""
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}.")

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
        trainer = getattr(self, "trainer", None)
        if trainer is None:
            raise RuntimeError(
                "Trainer has not been configured for this client. "
                "Ensure `configure()` has been called successfully."
            )
        return trainer

    def configure_strategies(
        self,
        *,
        lifecycle_strategy: strategies.LifecycleStrategy | None = None,
        payload_strategy: strategies.PayloadStrategy | None = None,
        training_strategy: strategies.TrainingStrategy | None = None,
        reporting_strategy: strategies.ReportingStrategy | None = None,
        communication_strategy: strategies.CommunicationStrategy | None = None,
    ) -> None:
        """Build the runtime once, after a base client has prepared its context."""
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

        self._composable = ComposableClient(
            owner=self,
            context=self._context,
            lifecycle_strategy=lifecycle_strategy,
            payload_strategy=payload_strategy,
            training_strategy=training_strategy,
            reporting_strategy=reporting_strategy,
            communication_strategy=communication_strategy,
        )

    def _sync_to_context(self, attrs: Iterable[str] | None = None) -> None:
        """Propagate selected owner attributes to the shared context."""
        composable = self._require_composable()
        if attrs is None:
            attrs = composable._SYNC_ATTRS
        composable._sync_context_from_owner(attrs)

    def _sync_from_context(self, attrs: Iterable[str] | None = None) -> None:
        """Propagate selected context attributes back to the owner."""
        composable = self._require_composable()
        if attrs is None:
            attrs = composable._SYNC_ATTRS
        composable._sync_owner_from_context(attrs)

    async def start_client(self) -> None:
        """Startup function for a client."""
        composable = self._require_composable()
        await composable.start_client()

    def get_edge_server_id(self):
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

    async def _payload_to_arrive(self, response) -> None:
        """Upon receiving a response from the server."""
        await self._require_composable().on_payload_to_arrive(response)

    async def _handle_payload(self, inbound_payload):
        """Handles the inbound payload upon receiving it from the server."""
        await self._require_composable().handle_server_payload(inbound_payload)

    def inbound_received(self, inbound_processor):
        """
        Override this method to complete additional tasks before the inbound processors start to
        process the data received from the server.
        """

    def outbound_ready(self, report, outbound_processor):
        """
        Override this method to complete additional tasks before the outbound processors start
        to process the data to be sent to the server.
        """

    async def _chunk_arrived(self, data) -> None:
        """Upon receiving a chunk of data from the server."""
        await self._require_composable().on_chunk(data)

    async def _request_update(self, data) -> None:
        """Upon receiving a request for an urgent model update."""
        await self._require_composable().on_request_update(data)

    async def _payload_arrived(self, client_id) -> None:
        """Upon receiving a portion of the new payload from the server."""
        await self._require_composable().on_payload_arrived(client_id)

    async def _payload_done(self, client_id, s3_key=None) -> None:
        """Upon receiving all the new payload from the server."""
        await self._require_composable().on_payload_done(client_id, s3_key=s3_key)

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
        self._context.callback_handler = self.callback_handler
        if self._composable is not None:
            self._composable.check_early_answers()

    @abstractmethod
    async def _train(self):
        """The machine learning training workload on a client."""

    @abstractmethod
    def configure(self) -> None:
        """Prepare this client for training."""

    @abstractmethod
    def _load_data(self) -> None:
        """Generating data and loading them onto this client."""

    @abstractmethod
    def _allocate_data(self) -> None:
        """Allocate training or testing dataset of this client."""

    @abstractmethod
    def _load_payload(self, server_payload) -> None:
        """Loading the payload onto this client."""
