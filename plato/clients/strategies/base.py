"""
Base strategy interfaces for the composable client architecture.

This module defines `ClientContext`, which every client extends, and the abstract
strategy interfaces of a client. `ComposableClient` calls the strategies.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any


class ClientContext:
    """What the strategies of a client share.

    The client itself is the context: `plato.clients.base.Client` extends this class.
    Strategies read and set these fields, and keep values of their own in `state`.
    """

    client_id: int = 0
    current_round: int = 0
    # Set at the clients of an edge server, where current_round starts over.
    current_global_round: int = 0
    # The edge server for which this client works.
    server: Any = None
    edge_server_id: int | None = None

    # The parts that the constructor of the client received
    custom_model: Any = None
    custom_datasource: Any = None
    custom_algorithm: Any = None
    custom_trainer: Any = None
    trainer_callbacks: Any = None

    # The parts in use, and the data of the client that the process plays now
    model: Any = None
    datasource: Any = None
    algorithm: Any = None
    trainer: Any = None
    trainset: Any = None
    testset: Any = None
    sampler: Any = None
    testset_sampler: Any = None

    outbound_processor: Any = None
    inbound_processor: Any = None
    callback_handler: Any = None

    comm_simulation: bool = True
    sio: Any = None
    s3_client: Any = None
    server_payload: Any = None
    download_time: float = 0.0
    processing_time: float = 0.0
    latest_report: Any = None

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.state: dict[str, Any] = {}
        self.processor_kwargs: dict[str, Any] = {}

    def __repr__(self) -> str:
        return f"Client #{self.client_id}"

    def share_identity(self) -> None:
        """Give the trainer and the algorithm the number and the round of the client."""
        if self.trainer is not None:
            # The number comes last: it tells the strategies of the trainer.
            self.trainer.current_round = self.current_round
            self.trainer.current_global_round = self.current_global_round
            self.trainer.set_client_id(self.client_id)
        if self.algorithm is not None:
            self.algorithm.set_client_id(self.client_id)

    def inbound_received(self, inbound_processor: Any) -> None:
        """
        Override this method to complete additional tasks before the inbound processors start to
        process the data received from the server.
        """

    def outbound_ready(self, report: Any, outbound_processor: Any) -> None:
        """
        Override this method to complete additional tasks before the outbound processors start
        to process the data to be sent to the server.
        """

    def customize_report(self, report: Any) -> Any:
        """Customizes the report with any additional information."""
        return report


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
        context.download_time = 0.0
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
        if not getattr(report, "update_response", False):
            # An early answer reuses only the work before training began.
            context.state.setdefault("visits", {})[context.client_id] = (
                context.current_round,
                context.download_time,
                context.processing_time,
            )
        report.comm_time = context.download_time
        processor = context.outbound_processor
        self.outbound_ready(context, report, payload)
        if context.callback_handler is not None:
            context.callback_handler.call_event(
                "on_outbound_ready", context, report, processor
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
