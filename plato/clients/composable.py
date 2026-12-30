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
from typing import TYPE_CHECKING, Any

import socketio

from plato.clients.transport import TransportLimits, load_pickle
from plato.config import Config
from plato.utils import s3

if TYPE_CHECKING:
    from plato.clients.base import Client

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
            session = self.core.client.sio.sid
            async with self._processing:
                if session != self.core.client.sio.sid:
                    return
                return await handler(*args)
        except Exception as exc:
            LOGGER.exception("Client failed while handling %s.", event)
            self.core.client.state.setdefault("socket_error", exc)
            if event != "disconnect":
                await self.core.client.sio.disconnect()

    async def on_client_error(self, data: dict) -> None:
        """The server refused this registration or transfer."""
        raise ConnectionError(data["message"])

    async def on_connect(self) -> None:
        await self.core.reset_disconnect_state()
        self.core.client.state.pop("socket_error", None)
        client = self.core.client
        LOGGER.info("[Client #%d] Connected to the server.", client.client_id)
        await self.core.client.sio.emit("client_alive", {"id": client.client_id})
        LOGGER.info("[Client #%d] Waiting to be selected.", client.client_id)

    async def on_disconnect(self, reason: Any | None = None) -> None:
        try:
            client = self.core.client
            should_handle, disconnect_reason = await self.core.reserve_disconnect(
                reason
            )
            if not should_handle:
                return
            client.payload_strategy.teardown(client)
            if disconnect_reason is not None:
                LOGGER.info(
                    "[Client #%d] The server disconnected the connection (%s).",
                    client.client_id,
                    disconnect_reason,
                )
            else:
                LOGGER.info(
                    "[Client #%d] The server disconnected the connection.",
                    client.client_id,
                )
            shutdown_delay = getattr(
                getattr(Config(), "clients", object()), "shutdown_delay", 1.0
            )
            if shutdown_delay and shutdown_delay > 0:
                await asyncio.sleep(shutdown_delay)
            try:
                client._clear_checkpoint_files()
            except SystemExit as exc:
                LOGGER.warning(
                    "[Client #%d] Cleanup raised SystemExit (%s); ignoring.",
                    client.client_id,
                    exc,
                )
            else:
                LOGGER.info(
                    "[Client #%d] Disconnect cleanup finished.",
                    client.client_id,
                )
        except SystemExit as exc:
            LOGGER.warning(
                "[Client #%d] Disconnect handler raised SystemExit (%s); ignoring.",
                self.core.client.client_id,
                exc,
            )

    async def on_connect_error(self, data: Any) -> None:
        client = self.core.client
        LOGGER.info(
            "[Client #%d] A connection attempt to the server failed.",
            client.client_id,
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

    The engine leads its client through the events of a run and calls the strategies.
    Their context is the client itself.
    """

    def __init__(self, client: Client) -> None:
        self.client = client
        self._strategies = (
            client.lifecycle_strategy,
            client.payload_strategy,
            client.training_strategy,
            client.reporting_strategy,
            client.communication_strategy,
        )

        self._disconnect_lock = asyncio.Lock()
        self._disconnect_handled = False
        self._disconnect_reason: str | None = None

        self.check_early_answers()

        for strategy in self._strategies:
            strategy.setup(client)

    def check_early_answers(self) -> None:
        """Stop at the start if this method cannot answer from an earlier model."""
        if not getattr(Config().server, "request_update", False):
            return
        parts = (*self._strategies, *self.client.callback_handler)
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
        if (
            getattr(Config().algorithm, "cross_silo", False)
            and not Config().is_edge_server()
        ):
            self.client.edge_server_id = self.client.get_edge_server_id()
            LOGGER.info(
                "[Client #%d] Contacting Edge Server #%d.",
                self.client.client_id,
                self.client.edge_server_id,
            )
        else:
            if not getattr(Config().server, "disable_clients", False):
                await asyncio.sleep(5)
            LOGGER.info("[%s] Contacting the server.", self.client)

        client_cfg = getattr(Config(), "clients", object())
        reconnection = getattr(client_cfg, "enable_reconnect", False)

        self.client.sio = socketio.AsyncClient(reconnection=reconnection)
        self.client.sio.register_namespace(
            ComposableClientEvents(namespace="/", core=self)
        )

        if hasattr(Config().server, "s3_endpoint_url"):
            self.client.s3_client = s3.S3()

        if getattr(Config().server, "use_https", False):
            uri = f"https://{Config().server.address}"
        else:
            uri = f"http://{Config().server.address}"

        if hasattr(Config().server, "port"):
            port = int(Config().server.port) + (self.client.edge_server_id or 0)
            uri = f"{uri}:{port}"

        LOGGER.info("[%s] Connecting to the server at %s.", self.client, uri)
        await self.client.sio.connect(uri, wait_timeout=600)

        try:
            await self.client.sio.wait()
            if error := self.client.state.pop("socket_error", None):
                raise error
            reason = self._disconnect_reason
            if getattr(Config().server, "disable_clients", False) and reason not in (
                None,
                self.client.sio.reason.CLIENT_DISCONNECT,
                self.client.sio.reason.SERVER_DISCONNECT,
            ):
                raise ConnectionError(f"Lost connection to the server ({reason}).")
        except asyncio.CancelledError:
            LOGGER.info(
                "[Client #%d] Socket wait task cancelled; shutting down.",
                self.client.client_id,
            )
        finally:
            if self.client.sio.connected:
                await self.client.sio.disconnect()

    def _check_device_id(self, client_id: int) -> None:
        if getattr(Config().server, "disable_clients", False) and (
            client_id != self.client.client_id
        ):
            raise ValueError("Server assignment conflicts with device identity.")

    def _load_data_and_model(self) -> None:
        client = self.client
        client.lifecycle_strategy.load_data(client)
        client.lifecycle_strategy.configure(client)
        client.lifecycle_strategy.allocate_data(client)

    def _forget_previous_run(self) -> None:
        """Start over, keeping only the identity, connection and dataset."""
        client = self.client
        LOGGER.info("[%s] Starting without the state of the previous run.", client)
        client.trainer = client.algorithm = None
        client.state.clear()
        for strategy in self._strategies:
            strategy.setup(client)
        client.state["initial_configure"] = client.configure

    async def on_payload_to_arrive(self, response: dict) -> None:
        """Handle notification that a new payload is about to arrive."""
        client = self.client
        self._check_device_id(response["id"])
        session_id = response["session_id"]
        new_run = session_id != Config.params.get("session_id")
        Config.params["session_id"] = session_id
        client.client_id = response["id"]
        client.current_round = response["current_round"]
        client.current_global_round = response.get("current_global_round", 0)
        if new_run and client.trainer is not None:
            self._forget_previous_run()

        LOGGER.info("[Client #%d] Selected by the server.", client.client_id)

        session = getattr(client.sio, "sid", None)
        # Some response hooks already need the trainer on the first assignment.
        if configure := client.state.pop("initial_configure", None):
            await asyncio.to_thread(configure)
        # A trainer may build a model for the new client.
        await asyncio.to_thread(client.share_identity)
        client.lifecycle_strategy.process_server_response(client, response)

        await asyncio.to_thread(self._load_data_and_model)
        if session != getattr(client.sio, "sid", None):
            return

        client.payload_strategy.reset_payload(client)
        if client.comm_simulation:
            payload_filename = response["payload_filename"]
            size = os.path.getsize(payload_filename)
            limits = TransportLimits.from_config()
            if size > min(limits.max_payload_bytes, limits.max_buffered_bytes):
                raise ValueError("Simulated server payload exceeds byte limit.")
            with open(payload_filename, "rb") as payload_file:
                raw = payload_file.read(size + 1)
            if len(raw) != size:
                raise ValueError("Simulated server payload changed during transfer.")
            client.server_payload = load_pickle(raw)

            payload_size = sys.getsizeof(pickle.dumps(client.server_payload))

            LOGGER.info(
                "[%s] Received %.2f MB of payload data from the server (simulated).",
                client,
                payload_size / 1024**2,
            )
            await self.handle_server_payload(client.server_payload)

    async def on_chunk(self, data: bytes) -> None:
        """Handle an incoming payload chunk."""
        await self.client.payload_strategy.accumulate_chunk(self.client, data)

    async def on_payload_arrived(self, client_id: int) -> None:
        """Handle completion of a payload part (for multi-part payloads)."""
        await self.client.payload_strategy.commit_chunk_group(
            self.client, client_id=client_id
        )

    async def on_payload_done(
        self, client_id: int, *, s3_key: str | None = None
    ) -> None:
        """Handle completion of the payload transfer."""
        payload = await self.client.payload_strategy.finalise_inbound_payload(
            self.client, client_id=client_id, s3_key=s3_key
        )
        await self.handle_server_payload(payload)

    async def handle_server_payload(self, server_payload: Any) -> None:
        """Process a fully received server payload."""
        client = self.client
        # An urgent request must never find a model from an earlier training.
        client._clear_checkpoint_files()
        client.state.setdefault("rounds", {})[client.client_id] = client.current_round
        await client.payload_strategy.handle_server_payload(
            client,
            server_payload,
            training=client.training_strategy,
            reporting=client.reporting_strategy,
            communication=client.communication_strategy,
        )

    async def on_request_update(self, data: dict) -> None:
        """Handle urgent update requests from the server."""
        client_id = data["client_id"]
        self._check_device_id(client_id)
        requested_time = data["time"]

        LOGGER.info(
            "[Client #%s] Urgent request received for model update at time %s.",
            client_id,
            requested_time,
        )

        current_round = self.client.state.get("rounds", {}).get(client_id)
        if current_round is None:
            raise RuntimeError(f"Client {client_id} has not trained in this process.")

        # This process may play another client by now. It stays that client: only a copy
        # answers for the requested one.
        client = copy.copy(self.client)
        client.client_id, client.current_round = client_id, current_round
        client.lifecycle_strategy.configure_processors(client)
        client.processing_time = 0.0

        report = client.reporting_strategy.early_report(client, requested_time)
        client.latest_report = report
        model = client.trainer.obtain_model_at_time(client_id, requested_time)
        payload = client.training_strategy.payload(client, model, report)
        report.comm_time = time.time()
        await client.payload_strategy.send(
            client, report, payload, client.communication_strategy
        )
