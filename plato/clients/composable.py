"""
Composable client runtime that orchestrates strategy-based execution.

The `ComposableClient` coordinates lifecycle, payload, training, reporting,
and communication strategies of one client.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import pickle
import sys
import time
from collections.abc import Iterable, Sequence
from typing import Any

import socketio

from plato.clients.strategies import (
    ClientContext,
    CommunicationStrategy,
    LifecycleStrategy,
    PayloadStrategy,
    ReportingStrategy,
    TrainingStrategy,
)
from plato.clients.transport import TransportLimits, load_pickle
from plato.config import Config
from plato.utils import s3

LOGGER = logging.getLogger(__name__)


class ComposableClientEvents(socketio.AsyncClientNamespace):
    """Socket.IO namespace that forwards events to the composable core."""

    def __init__(self, namespace: str, core: ComposableClient) -> None:
        super().__init__(namespace)
        self.core = core
        self._processing = asyncio.Lock()

    async def trigger_event(self, event: str, *args: Any) -> Any:
        """Surface handler failures to the caller waiting on the connection."""
        handler = getattr(self, f"on_{event}", None)
        if handler is None:
            return
        try:
            if event in ("connect", "disconnect", "connect_error", "client_error"):
                return await handler(*args)
            # A new assignment can arrive while a previous connection's
            # training thread is still using the same model.
            session = self.core.context.sio.sid
            async with self._processing:
                if session != self.core.context.sio.sid:
                    return
                return await handler(*args)
        except Exception as exc:
            LOGGER.exception("Client failed while handling %s.", event)
            self.core.context.state.setdefault("socket_error", exc)
            if event != "disconnect":
                await self.core.context.sio.disconnect()

    async def on_client_error(self, data: dict) -> None:
        """The server refused this registration or transfer."""
        raise ConnectionError(data["message"])

    async def on_connect(self) -> None:
        await self.core.reset_disconnect_state()
        self.core.context.state.pop("socket_error", None)
        owner = self.core.owner
        LOGGER.info("[Client #%d] Connected to the server.", owner.client_id)
        await self.core.context.sio.emit("client_alive", {"id": owner.client_id})
        LOGGER.info("[Client #%d] Waiting to be selected.", owner.client_id)

    async def on_disconnect(self, reason: Any | None = None) -> None:
        try:
            owner = self.core.owner
            should_handle, disconnect_reason = await self.core.reserve_disconnect(
                reason
            )
            if not should_handle:
                return
            self.core.payload_strategy.teardown(self.core.context)
            if disconnect_reason is not None:
                LOGGER.info(
                    "[Client #%d] The server disconnected the connection (%s).",
                    owner.client_id,
                    disconnect_reason,
                )
            else:
                LOGGER.info(
                    "[Client #%d] The server disconnected the connection.",
                    owner.client_id,
                )
            shutdown_delay = getattr(
                getattr(Config(), "clients", object()), "shutdown_delay", 1.0
            )
            if shutdown_delay and shutdown_delay > 0:
                await asyncio.sleep(shutdown_delay)
            try:
                owner._clear_checkpoint_files()
            except SystemExit as exc:
                LOGGER.warning(
                    "[Client #%d] Cleanup raised SystemExit (%s); ignoring.",
                    owner.client_id,
                    exc,
                )
            else:
                LOGGER.info(
                    "[Client #%d] Disconnect cleanup finished.",
                    owner.client_id,
                )
        except SystemExit as exc:
            LOGGER.warning(
                "[Client #%s] Disconnect handler raised SystemExit (%s); ignoring.",
                getattr(self.core.owner, "client_id", "?"),
                exc,
            )

    async def on_connect_error(self, data: Any) -> None:
        owner = self.core.owner
        LOGGER.info(
            "[Client #%d] A connection attempt to the server failed.",
            owner.client_id,
        )

    async def on_payload_to_arrive(self, data: dict) -> None:
        await self.core.on_payload_to_arrive(data["response"])

    async def on_request_update(self, data: dict) -> None:
        await self.core.on_request_update(data)

    async def on_chunk(self, data: dict) -> None:
        await self.core.on_chunk(data["data"])

    async def on_payload(self, data: dict) -> None:
        await self.core.on_payload_arrived(data["id"])

    async def on_payload_done(self, data: dict) -> None:
        if "s3_key" in data:
            await self.core.on_payload_done(data["id"], s3_key=data["s3_key"])
        else:
            await self.core.on_payload_done(data["id"])


class ComposableClient:
    """
    Core engine for the composable client runtime.

    The engine maintains a shared `ClientContext`, keeps it in sync with its
    client, and delegates lifecycle events to strategies.
    """

    _SYNC_ATTRS: Sequence[str] = (
        "client_id",
        "current_round",
        "datasource",
        "trainer",
        "algorithm",
        "model",
        "trainset",
        "testset",
        "sampler",
        "testset_sampler",
        "outbound_processor",
        "inbound_processor",
        "callback_handler",
        "comm_simulation",
        "sio",
        "s3_client",
        "server_payload",
        "chunks",
        "processing_time",
        "payload",
        "report",
        "latest_report",
    )

    def __init__(
        self,
        *,
        owner: Any,
        context: ClientContext | None = None,
        lifecycle_strategy: LifecycleStrategy,
        payload_strategy: PayloadStrategy,
        training_strategy: TrainingStrategy,
        reporting_strategy: ReportingStrategy,
        communication_strategy: CommunicationStrategy,
    ) -> None:
        self.owner = owner
        self.context = context or ClientContext()
        self.context.owner = owner

        self.lifecycle_strategy = lifecycle_strategy
        self.payload_strategy = payload_strategy
        self.training_strategy = training_strategy
        self.reporting_strategy = reporting_strategy
        self.communication_strategy = communication_strategy

        self._strategies: Iterable[Any] = (
            self.lifecycle_strategy,
            self.payload_strategy,
            self.training_strategy,
            self.reporting_strategy,
            self.communication_strategy,
        )

        self._disconnect_lock = asyncio.Lock()
        self._disconnect_handled = False
        self._disconnect_reason: str | None = None

        self._sync_context_from_owner()
        self.check_early_answers()

        for strategy in self._strategies:
            strategy.setup(self.context)

    def check_early_answers(self) -> None:
        """Stop at the start if this method cannot answer from an earlier model."""
        if not getattr(Config().server, "request_update", False):
            return
        parts = (*self._strategies, *(self.context.callback_handler or ()))
        names = [
            type(part).__name__
            for part in parts
            if not getattr(part, "answers_early", True)
        ]
        if getattr(Config().algorithm, "cross_silo", False):
            names.append("Cross-silo training")
        if names:
            raise ValueError(
                f"{', '.join(names)} cannot answer from an earlier model of the "
                "training. Leave out server.request_update = true."
            )

    def _sync_context_from_owner(self, attrs: Iterable[str] | None = None) -> None:
        """Copy selected attributes from the owner to the shared context."""
        fields = attrs or self._SYNC_ATTRS
        for attr in fields:
            if attr == "chunks":
                setattr(self.context, attr, getattr(self.owner, attr, []))
                continue
            if hasattr(self.owner, attr):
                setattr(self.context, attr, getattr(self.owner, attr))

    def _sync_owner_from_context(self, attrs: Iterable[str] | None = None) -> None:
        """Copy selected attributes from the shared context back to the owner."""
        fields = attrs or self._SYNC_ATTRS
        for attr in fields:
            if hasattr(self.context, attr):
                setattr(self.owner, attr, getattr(self.context, attr))

    async def reserve_disconnect(
        self, reason: Any | None = None
    ) -> tuple[bool, str | None]:
        """Ensure disconnect handling runs exactly once and capture the reason."""
        normalized_reason: str | None = None
        if reason not in (None, ""):
            candidate = str(reason).strip()
            if candidate:
                normalized_reason = candidate

        async with self._disconnect_lock:
            if normalized_reason is not None:
                self._disconnect_reason = normalized_reason

            if self._disconnect_handled:
                return False, self._disconnect_reason

            self._disconnect_handled = True
            if self._disconnect_reason is None:
                self._disconnect_reason = normalized_reason

            return True, self._disconnect_reason

    async def reset_disconnect_state(self) -> None:
        """Allow subsequent connections/disconnects to be handled normally."""
        async with self._disconnect_lock:
            self._disconnect_handled = False
            self._disconnect_reason = None

    async def start_client(self) -> None:
        """Entry point that connects to the server and waits for events."""
        self._sync_context_from_owner()

        if (
            getattr(Config().algorithm, "cross_silo", False)
            and not Config().is_edge_server()
        ):
            self.owner.edge_server_id = self.owner.get_edge_server_id()
            LOGGER.info(
                "[Client #%d] Contacting Edge Server #%d.",
                self.owner.client_id,
                self.owner.edge_server_id,
            )
        else:
            if not getattr(Config().server, "disable_clients", False):
                await asyncio.sleep(5)
            LOGGER.info("[%s] Contacting the server.", self.owner)

        client_cfg = getattr(Config(), "clients", object())
        reconnection = getattr(client_cfg, "enable_reconnect", False)

        self.context.sio = socketio.AsyncClient(reconnection=reconnection)
        self.context.sio.register_namespace(
            ComposableClientEvents(namespace="/", core=self)
        )

        if hasattr(Config().server, "s3_endpoint_url"):
            self.context.s3_client = s3.S3()

        if getattr(Config().server, "use_https", False):
            uri = f"https://{Config().server.address}"
        else:
            uri = f"http://{Config().server.address}"

        if hasattr(Config().server, "port"):
            if (
                getattr(Config().algorithm, "cross_silo", False)
                and not Config().is_edge_server()
            ):
                uri = f"{uri}:{int(Config().server.port) + int(self.owner.edge_server_id)}"
            else:
                uri = f"{uri}:{Config().server.port}"

        LOGGER.info("[%s] Connecting to the server at %s.", self.owner, uri)
        self._sync_owner_from_context(("sio", "s3_client"))
        await self.context.sio.connect(uri, wait_timeout=600)

        try:
            await self.context.sio.wait()
            if error := self.context.state.pop("socket_error", None):
                raise error
            reason = self._disconnect_reason
            if getattr(Config().server, "disable_clients", False) and reason not in (
                None,
                self.context.sio.reason.CLIENT_DISCONNECT,
                self.context.sio.reason.SERVER_DISCONNECT,
            ):
                raise ConnectionError(f"Lost connection to the server ({reason}).")
        except asyncio.CancelledError:
            LOGGER.info(
                "[Client #%d] Socket wait task cancelled; shutting down.",
                self.owner.client_id,
            )
        finally:
            if self.context.sio.connected:
                await self.context.sio.disconnect()

    def _check_device_id(self, client_id: int) -> None:
        if getattr(Config().server, "disable_clients", False) and (
            client_id != self.context.client_id
        ):
            raise ValueError("Server assignment conflicts with device identity.")

    def _load_data_and_model(self) -> None:
        self.lifecycle_strategy.load_data(self.context)
        self._sync_owner_from_context()
        self.lifecycle_strategy.configure(self.context)
        self._sync_owner_from_context()
        self.lifecycle_strategy.allocate_data(self.context)
        self._sync_owner_from_context()

    def _forget_previous_run(self) -> None:
        """Start over, keeping only the identity, connection and dataset."""
        LOGGER.info("[%s] Starting without the state of the previous run.", self.owner)
        self.context.trainer = self.context.algorithm = None
        self._sync_owner_from_context(("trainer", "algorithm"))
        self.context.state.clear()
        for strategy in self._strategies:
            strategy.setup(self.context)
        self.context.state["initial_configure"] = self.owner.configure

    async def on_payload_to_arrive(self, response: dict) -> None:
        """Handle notification that a new payload is about to arrive."""
        self._sync_context_from_owner()

        self._check_device_id(response["id"])
        session_id = response["session_id"]
        new_run = session_id != Config.params.get("session_id")
        Config.params["session_id"] = session_id
        if new_run and self.context.trainer is not None:
            self._forget_previous_run()
        self.context.current_round = response["current_round"]
        self.context.current_global_round = response.get("current_global_round", 0)
        self.context.client_id = response["id"]
        self._sync_owner_from_context(("current_round", "client_id"))

        LOGGER.info("[Client #%d] Selected by the server.", self.owner.client_id)

        session = getattr(self.context.sio, "sid", None)
        # Some response hooks already need the trainer on the first assignment.
        if configure := self.context.state.pop("initial_configure", None):
            await asyncio.to_thread(configure)
        self.lifecycle_strategy.process_server_response(self.context, response)
        self._sync_owner_from_context()

        await asyncio.to_thread(self._load_data_and_model)
        if session != getattr(self.context.sio, "sid", None):
            return

        self.payload_strategy.reset_payload(self.context)
        self._sync_owner_from_context(("server_payload", "processing_time", "chunks"))

        if self.context.comm_simulation:
            payload_filename = response["payload_filename"]
            size = os.path.getsize(payload_filename)
            limits = TransportLimits.from_config()
            if size > min(limits.max_payload_bytes, limits.max_buffered_bytes):
                raise ValueError("Simulated server payload exceeds byte limit.")
            with open(payload_filename, "rb") as payload_file:
                raw = payload_file.read(size + 1)
            if len(raw) != size:
                raise ValueError("Simulated server payload changed during transfer.")
            self.context.server_payload = load_pickle(raw)

            payload_size = sys.getsizeof(pickle.dumps(self.context.server_payload))

            LOGGER.info(
                "[%s] Received %.2f MB of payload data from the server (simulated).",
                self.owner,
                payload_size / 1024**2,
            )

            self._sync_owner_from_context(("server_payload",))
            await self.handle_server_payload(self.context.server_payload)
        else:
            self.context.server_payload = None
            self._sync_owner_from_context(("server_payload",))

    async def on_chunk(self, data: bytes) -> None:
        """Handle an incoming payload chunk."""
        self._sync_context_from_owner(("chunks",))
        await self.payload_strategy.accumulate_chunk(self.context, data)
        self._sync_owner_from_context(("chunks",))

    async def on_payload_arrived(self, client_id: int) -> None:
        """Handle completion of a payload part (for multi-part payloads)."""
        await self.payload_strategy.commit_chunk_group(
            self.context, client_id=client_id
        )
        self._sync_owner_from_context(("server_payload", "chunks"))

    async def on_payload_done(
        self, client_id: int, *, s3_key: str | None = None
    ) -> None:
        """Handle completion of the payload transfer."""
        payload = await self.payload_strategy.finalise_inbound_payload(
            self.context, client_id=client_id, s3_key=s3_key
        )
        self._sync_owner_from_context(("server_payload",))
        await self.handle_server_payload(payload)

    async def handle_server_payload(self, server_payload: Any) -> None:
        """Process a fully received server payload."""
        self._sync_context_from_owner()
        # An urgent request must never find a model from an earlier training.
        self.owner._clear_checkpoint_files()
        rounds = self.context.state.setdefault("rounds", {})
        rounds[self.context.client_id] = self.context.current_round
        await self.payload_strategy.handle_server_payload(
            self.context,
            server_payload,
            training=self.training_strategy,
            reporting=self.reporting_strategy,
            communication=self.communication_strategy,
        )
        self._sync_owner_from_context(
            (
                "processing_time",
                "latest_report",
            )
        )

    async def on_request_update(self, data: dict) -> None:
        """Handle urgent update requests from the server."""
        self._sync_context_from_owner()
        client_id = data["client_id"]
        self._check_device_id(client_id)
        requested_time = data["time"]

        LOGGER.info(
            "[Client #%s] Urgent request received for model update at time %s.",
            client_id,
            requested_time,
        )

        current_round = self.context.state.get("rounds", {}).get(client_id)
        if current_round is None:
            raise RuntimeError(f"Client {client_id} has not trained in this process.")

        # This process may play another client by now. It stays that client: only a copy
        # of the client and its context answers for the requested one.
        context = copy.copy(self.context)
        context.owner = owner = copy.copy(self.owner)
        owner._context = context
        for part in (context, owner):
            part.client_id = client_id
            part.current_round = current_round
        self.lifecycle_strategy.configure_processors(context)
        owner.outbound_processor = context.outbound_processor
        context.processing_time = 0.0

        report = self.reporting_strategy.early_report(context, requested_time)
        model = context.trainer.obtain_model_at_time(client_id, requested_time)
        payload = self.training_strategy.payload(context, model, report)
        report.comm_time = time.time()
        await self.payload_strategy.send(
            context, report, payload, self.communication_strategy
        )
