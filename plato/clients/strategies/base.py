"""
Base strategy interfaces for the composable client architecture.

This module defines the shared `ClientContext` container and the abstract
strategy interfaces of a client. `ComposableClient` calls the strategies.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple


class ClientContext:
    """
    Shared context passed between client strategies during execution.

    The context allows strategies to:
    - Access common client state (IDs, trainer, datasource, processors, etc.)
    - Share transient data via the `state` dictionary
    - Exchange communication metadata such as socket clients or timers

    Attributes capture the state managed today by `plato.clients.base.Client`
    and `plato.clients.simple.Client`. They will be populated by the upcoming
    composable client implementation.
    """

    def __init__(self) -> None:
        self.owner: Any | None = None
        self.client_id: int = 0
        self.current_round: int = 0
        self.current_global_round: int = 0

        # Data and learning stack
        self.datasource: Any = None
        self.custom_datasource: Any | None = None
        self.trainer: Any = None
        self.custom_trainer: Any | None = None
        self.trainer_callbacks: Any | None = None
        self.algorithm: Any = None
        self.custom_algorithm: Any | None = None
        self.model: Any = None
        self.custom_model: Any | None = None

        # Dataset partitions
        self.trainset: Any = None
        self.testset: Any = None
        self.sampler: Any = None
        self.testset_sampler: Any = None

        # Payload processors and callbacks
        self.outbound_processor: Any = None
        self.inbound_processor: Any = None
        self.callback_handler: Any = None
        self.reporting_callback: Any | None = None
        self.report_customizer: Any | None = None

        # Communication artefacts
        self.comm_simulation: bool = True
        self.sio: Any = None
        self.s3_client: Any = None
        self.server_payload: Any = None
        self.chunks: list[bytes] = []

        # Runtime measurements
        self.processing_time: float = 0.0
        self.latest_report: Any = None

        # Shared dictionaries for strategies
        self.state: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.timers: dict[str, float] = {}
        self.processor_kwargs: dict[str, Any] = {}

    def __repr__(self) -> str:
        """Return a readable identifier for logging/debugging."""
        if self.owner is not None:
            return repr(self.owner)
        return f"ClientContext(client_id={self.client_id}, round={self.current_round})"


class ClientStrategy(ABC):
    """
    Base class for all client strategies.

    Strategies may override `setup`/`teardown` for custom initialisation or
    cleanup, mirroring the behaviour of trainer strategies.
    """

    # Whether this part is also right for an early answer, which the server asks for
    # with `server.request_update` and which holds the model of an earlier epoch.
    # A class with a `train` or `build_report` of its own may need the end of the
    # training. It cannot answer early unless it says so itself.
    answers_early = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own = vars(cls)
        if "answers_early" not in own and ("train" in own or "build_report" in own):
            cls.answers_early = False

    def setup(self, context: ClientContext) -> None:
        """Prepare `context.state` when attached to a client and for each new run."""

    def teardown(self, context: ClientContext) -> None:
        """Optional hook executed when the client lifecycle finishes."""


class LifecycleStrategy(ClientStrategy):
    """Strategy interface governing configure/load/allocate stages."""

    @abstractmethod
    def process_server_response(
        self, context: ClientContext, server_response: dict[str, Any]
    ) -> None:
        """Apply client-specific processing to a server response."""

    @abstractmethod
    def load_data(self, context: ClientContext) -> None:
        """Generate or reload the client's datasource."""

    @abstractmethod
    def configure(self, context: ClientContext) -> None:
        """Construct trainers, algorithms, processors, and callbacks."""

    def configure_processors(self, context: ClientContext) -> None:
        """Create the processors for the client and trainer in the context."""

    @abstractmethod
    def allocate_data(self, context: ClientContext) -> None:
        """Assign train/test partitions to the client."""


class PayloadStrategy(ClientStrategy):
    """Strategy interface for inbound/outbound payload orchestration."""

    def reset_payload(self, context: ClientContext) -> None:
        """Reset buffers before receiving a new server payload."""
        context.server_payload = None
        context.chunks.clear()
        context.processing_time = 0.0

    def inbound_received(self, context: ClientContext) -> None:
        """Hook executed before inbound processors begin."""

    def outbound_ready(
        self,
        context: ClientContext,
        report: Any,
        outbound_payload: Any,
    ) -> None:
        """Hook executed before outbound processors begin."""

    async def send(
        self,
        context: ClientContext,
        report: Any,
        payload: Any,
        communication: CommunicationStrategy,
    ) -> None:
        """Send an answer. Normal and early answers both take these steps."""
        processor = context.outbound_processor
        self.outbound_ready(context, report, payload)
        if context.callback_handler is not None:
            context.callback_handler.call_event(
                "on_outbound_ready", context.owner or context, report, processor
            )

        tic = time.perf_counter()
        if processor is not None:
            payload = processor.process(payload)
        context.processing_time += time.perf_counter() - tic
        report.processing_time = context.processing_time

        await communication.send_report_and_payload(context, report, payload)

    async def accumulate_chunk(self, context: ClientContext, chunk: bytes) -> None:
        """Append an inbound payload chunk to the local buffer."""
        context.chunks.append(chunk)

    @abstractmethod
    async def commit_chunk_group(
        self,
        context: ClientContext,
        client_id: int,
    ) -> None:
        """Commit buffered chunks into the assembled payload container."""

    @abstractmethod
    async def finalise_inbound_payload(
        self,
        context: ClientContext,
        client_id: int,
        *,
        s3_key: str | None = None,
    ) -> Any:
        """
        Complete inbound payload assembly, returning the reconstructed payload.
        """

    @abstractmethod
    async def handle_server_payload(
        self,
        context: ClientContext,
        server_payload: Any,
        *,
        training: TrainingStrategy,
        reporting: ReportingStrategy,
        communication: CommunicationStrategy,
    ) -> None:
        """Full inbound processing pipeline ending with outbound transmission."""


class TrainingStrategy(ClientStrategy):
    """Strategy interface for payload loading and training execution."""

    @abstractmethod
    def load_payload(self, context: ClientContext, server_payload: Any) -> None:
        """Load processed server payload onto the client."""

    @abstractmethod
    async def train(self, context: ClientContext) -> tuple[Any, Any]:
        """Run local training and return (report, outbound_payload)."""

    def payload(self, context: ClientContext, model: Any, report: Any) -> Any:
        """Return what this method sends for a model of `context.client_id`.

        The model is the trained one or, for an early answer, one of an earlier epoch.
        The trainer in the context may have trained another client since then.
        """
        raise NotImplementedError


class ReportingStrategy(ClientStrategy):
    """Strategy interface for the reports of normal and early answers."""

    @abstractmethod
    def build_report(self, context: ClientContext, report: Any) -> Any:
        """Finalise the report produced after training."""

    @abstractmethod
    def early_report(self, context: ClientContext, requested_time: float) -> Any:
        """Return a new report of `context.client_id` for a moment of its training."""


class CommunicationStrategy(ClientStrategy):
    """Strategy interface for sending data to the server."""

    async def send_report(self, context: ClientContext, report: Any) -> None:
        """Send the client report to the server."""
        raise NotImplementedError

    async def send_payload(self, context: ClientContext, payload: Any) -> None:
        """Send the client payload to the server."""
        raise NotImplementedError

    async def send_report_and_payload(
        self, context: ClientContext, report: Any, payload: Any
    ) -> None:
        """Send both report metadata and payload to the server."""
        await self.send_report(context, report)
        await self.send_payload(context, payload)
