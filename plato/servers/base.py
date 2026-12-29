"""
The base class for federated learning servers.
"""

import asyncio
import heapq
import json
import logging
import math
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
from abc import abstractmethod
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import numpy as np
import socketio
from aiohttp import ClientError, web

from plato.callbacks.handler import CallbackHandler
from plato.callbacks.server import LogProgressCallback
from plato.client import (
    _current_startup_loop,
    _startup_loop,
    _startup_task,
    run,
)
from plato.clients.transport import (
    InboundTransfer,
    TransferError,
    TransportLimits,
    load_pickle,
    receive_s3_payload,
    use_file_transport,
    validate_s3_key,
)
from plato.config import Config
from plato.servers.strategies.base import ServerContext
from plato.servers.strategies.client_selection import RandomSelectionStrategy
from plato.utils import fonts, s3
from plato.utils.checkpoint_paths import (
    checkpoint_name,
    checkpoint_path,
    snapshot_details,
)

if TYPE_CHECKING:
    from plato.algorithms.base import Algorithm
    from plato.trainers.base import Trainer


# pylint: disable=unused-argument, protected-access
class ServerEvents(socketio.AsyncNamespace):
    """A custom namespace for socketio.AsyncServer."""

    def __init__(self, namespace, plato_server):
        super().__init__(namespace)
        self.plato_server = plato_server

    async def trigger_event(self, event: str, *args: Any) -> Any:
        """Reject malformed input locally and propagate server failures to run()."""
        server = self.plato_server
        # Socket.IO's own dispatch retries any TypeError in
        # on_disconnect, including one raised by aggregation after a loss.
        handler = getattr(self, f"on_{event}", None)
        if handler is None or server._closing:
            return
        try:
            if event not in ("connect", "disconnect"):
                if len(args) != 2 or not isinstance(args[1], dict):
                    raise TransferError(f"Invalid {event} message.")
                if event != "chunk" and type(args[1].get("id")) is not int:
                    raise TransferError("Expected an integer client id.")
            return await handler(*args)
        except TransferError as exc:
            # disconnect() dispatches another event and must run outside the lock.
            await server._reject_client(args[0], str(exc))
        except Exception as exc:
            logging.exception("[%s] Failed while handling %s.", server, event)
            server._stop(exc)

    async def on_connect(self, sid: str, environ: dict, auth: Any = None) -> None:
        """Upon a new connection from a client."""
        logging.info("[Server #%d] A new client just connected.", os.getpid())

    async def on_disconnect(self, sid, reason=None):
        """Upon a disconnection event."""
        logging.info("[Server #%d] An existing client just disconnected.", os.getpid())
        server = self.plato_server
        await server._run_round_action(server._client_disconnected, sid)

    async def on_client_alive(self, sid, data):
        """A new client arrived."""
        server = self.plato_server
        replaced = await server._run_round_action(
            server.register_client, sid, data["id"]
        )
        if replaced is not None:
            # Closing the old socket dispatches another disconnect under the lock.
            await server._reject_client(
                replaced, "replaced by a newer connection with the same client id"
            )

    async def on_client_report(self, sid, data):
        """An existing client sends a new report from local training."""
        await self.plato_server._client_report_arrived(
            sid, data["id"], data.get("report")
        )

    async def on_chunk(self, sid, data):
        """A chunk of data from the server arrived."""
        await self.plato_server._client_chunk_arrived(sid, data.get("data"))

    async def on_client_payload(self, sid, data):
        """An existing client sends a new payload from local training."""
        await self.plato_server._client_payload_arrived(sid, data["id"])

    async def on_client_payload_done(self, sid, data):
        """An existing client finished sending its payloads from local training."""
        await self.plato_server._client_payload_done(
            sid, data["id"], s3_key=data.get("s3_key")
        )


class Server:
    """The base class for federated learning servers."""

    def __init__(self, callbacks=None, client_selection_strategy=None):
        clients = Config().clients
        if not 1 <= clients.per_round <= clients.total_clients:
            raise ValueError(
                f"clients.per_round ({clients.per_round}) must be between 1 and "
                f"clients.total_clients ({clients.total_clients})."
            )
        self.sio = None
        self.client = None
        self.clients: dict[str, int] = {}
        self._workers: list[mp.Process] = []
        self._round_lock = asyncio.Lock()
        self._closing = False
        self._failure: Exception | None = None
        self._device_wait: asyncio.TimerHandle | None = None
        self.total_clients = 0
        # The client ids are stored for client selection
        self.clients_pool = []
        self.clients_per_round = 0
        self.selected_clients: list[int] = []
        self.selected_client_id = 0
        self.current_round = 0
        self.resumed_session = False
        if not Config().is_edge_server():
            Config.params["session_id"] = uuid4().hex
        # What `--resume` reads. "round" is the last completed regular round, or 0.
        self._record: dict[str, Any] = {
            "round": 0,
            "personalized": False,
            "accuracy": None,
            "export_pending": False,
        }
        self.algorithm = None
        self.trainer = None
        self.accuracy = math.nan
        self.accuracy_std = 0
        self.reports = {}
        self.updates = []
        self.client_payload = {}
        self.client_chunks = {}
        self.transport_limits = TransportLimits.from_config()
        self._session_assignments: dict[str, int] = {}
        self._inbound_transfers: dict[str, InboundTransfer] = {}
        self._queued_payload_bytes: dict[object, int] = {}
        self._completed_transfers: dict[str, object] = {}
        self.s3_client = None
        self.outbound_processor = None
        self.inbound_processor = None
        self.disable_clients = getattr(Config().server, "disable_clients", False)
        self.comm_simulation = use_file_transport()

        # Starting from the default server callback class, add all supplied server callbacks
        self.callbacks = [LogProgressCallback]
        if callbacks is not None:
            self.callbacks.extend(callbacks)
        self.callback_handler = CallbackHandler(self.callbacks)

        # Initialize server context for strategies
        self.context = ServerContext()

        # Initialize client selection strategy (default: random selection)
        self.client_selection_strategy = (
            client_selection_strategy or RandomSelectionStrategy()
        )

        # Accumulated communication overhead (MB) throughout the FL training session
        self.comm_overhead = 0

        # Downlink and uplink bandwidth (Mbps)
        # for computing communication time in communication simulation mode
        self.downlink_bandwidth = (
            Config().server.downlink_bandwidth
            if hasattr(Config().server, "downlink_bandwidth")
            else 100
        )
        self.uplink_bandwidth = (
            Config().server.uplink_bandwidth
            if hasattr(Config().server, "uplink_bandwidth")
            else 100
        )
        if Config().is_edge_server():
            if hasattr(Config().server, "edge_downlink_bandwidth"):
                self.downlink_bandwidth = Config().server.edge_downlink_bandwidth
            if hasattr(Config().server, "edge_uplink_bandwidth"):
                self.uplink_bandwidth = Config().server.edge_uplink_bandwidth

        # Use dictionaries to record downlink/uplink communication time of each client
        self.downlink_comm_time = {}
        self.uplink_comm_time = {}

        # States that need to be maintained for asynchronous FL

        # Clients whose new reports were received but not yet processed
        self.reported_clients = []

        # Clients who are still training since the last round of aggregation
        self.training_clients = {}

        # The wall clock time that is simulated to accommodate the fact that
        # clients can only run a batch at a time, controlled by `max_concurrency`
        self.initial_wall_time = time.time()
        self.wall_time = time.time()

        # The wall clock time when a communication round starts
        self.round_start_wall_time = self.wall_time

        # When simulating the wall clock time, the server needs to remember the
        # set of reporting clients received since the previous round of aggregation
        self.current_reported_clients = {}
        self.current_processed_clients = {}
        self.prng_state = random.getstate()

        self.ping_interval = getattr(Config().server, "ping_interval", 25)
        # Ping replies can queue behind an entire model transfer on a slow link.
        default_timeout = (
            self.transport_limits.payload_timeout + 30 if self.disable_clients else 3600
        )
        self.ping_timeout = getattr(Config().server, "ping_timeout", default_timeout)
        self.asynchronous_mode = False
        self.periodic_interval = 5
        self.staleness_bound = 1000
        self.minimum_clients = 1
        self.simulate_wall_time = False
        self.request_update = False
        self.trained_clients: list[int] = []

    def __repr__(self):
        return f"Server #{os.getpid()}"

    def __getattr__(self, name: str) -> Any:
        """Allow subclasses to inject dynamic attributes at runtime."""
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}.")

    def _require_sio(self) -> socketio.AsyncServer:
        """Return the socket.io server, ensuring it is configured."""
        if self.sio is None:
            raise RuntimeError(
                "Socket.IO server has not been initialised for this server instance."
            )
        return self.sio

    def require_trainer(self) -> "Trainer":
        """Return the trainer instance, ensuring it is available."""
        if self.trainer is None:
            raise RuntimeError(
                "Trainer has not been initialised on the server; "
                "call `init_trainer` before continuing."
            )
        return self.trainer

    def require_algorithm(self) -> "Algorithm":
        """Return the algorithm instance, ensuring it is available."""
        if self.algorithm is None:
            raise RuntimeError(
                "Algorithm has not been initialised on the server; "
                "call `get_algorithm` before continuing."
            )
        return self.algorithm

    def require_datasource(self) -> Any:
        """Return the datasource instance, ensuring it is available."""
        if self.datasource is None:
            raise RuntimeError("Datasource has not been initialised on the server.")
        return self.datasource

    def __str__(self):
        return f"Server #{os.getpid()}"

    def configure(self) -> None:
        """Initializes configuration settings based on the configuration file."""
        logging.info("[%s] Configuring the server...", self)

        self.device_wait_timeout = getattr(Config().server, "device_wait_timeout", 60)
        if self.disable_clients and (
            type(self.device_wait_timeout) not in (int, float)
            or not math.isfinite(self.device_wait_timeout)
            or self.device_wait_timeout <= 0
        ):
            raise ValueError("server.device_wait_timeout must be finite and positive.")

        # Are we operating in asynchronous mode?
        self.asynchronous_mode = (
            hasattr(Config().server, "synchronous") and not Config().server.synchronous
        )

        # What is the periodic interval for running our periodic task in asynchronous mode?
        self.periodic_interval = (
            Config().server.periodic_interval
            if hasattr(Config().server, "periodic_interval")
            else 5
        )

        # The staleness threshold is used to determine if a training clients should be
        # considered 'stale', if their starting round is too much behind the current round
        # on the server
        self.staleness_bound = (
            Config().server.staleness_bound
            if hasattr(Config().server, "staleness_bound")
            else 0
        )

        if not Config().is_central_server():
            # What is the minimum number of clients that must have reported before aggregation
            # takes place?
            self.minimum_clients = (
                Config().server.minimum_clients_aggregated
                if hasattr(Config().server, "minimum_clients_aggregated")
                else 1
            )
        else:
            # In cross-silo FL, what is the minimum number of edge servers that must have reported
            # before the central server conduct aggregation?
            self.minimum_clients = (
                Config().server.minimum_edges_aggregated
                if hasattr(Config().server, "minimum_edges_aggregated")
                else Config().algorithm.total_silos
            )

        # Are we simulating the wall clock time on the server? This is useful when the clients
        # are training in batches due to a lack of memory on the GPUs
        self.simulate_wall_time = (
            hasattr(Config().server, "simulate_wall_time")
            and Config().server.simulate_wall_time
        )

        # Do we wish to send urgent requests for model updates to the slow clients?
        self.request_update = (
            hasattr(Config().server, "request_update")
            and Config().server.request_update
        )

        # Compute the per-client uplink bandwidth
        if self.asynchronous_mode:
            self.uplink_bandwidth = self.uplink_bandwidth / self.minimum_clients
        else:
            self.uplink_bandwidth = self.uplink_bandwidth / self.clients_per_round

        # Setup server context for strategies
        self.context.server = self
        self.context.total_clients = self.total_clients
        self.context.clients_per_round = self.clients_per_round
        self.context.state["prng_state"] = self.prng_state

        # Setup client selection strategy
        self.client_selection_strategy.setup(self.context)

    def run(self, client=None, edge_server=None, edge_client=None, trainer=None):
        """Starts a run loop for the server."""
        with _startup_loop(_current_startup_loop()) as (loop, _):
            self.client = client
            self.configure()

            if Config().args.resume:
                self._resume_from_checkpoint()
                if self._record["export_pending"]:
                    self._export_model()
                finished = self.current_round + self._record["personalized"]
                if finished >= self._last_round():
                    logging.warning(
                        "[%s] This run has already finished after round %d. "
                        "Raise trainer.rounds to continue it.",
                        self,
                        self.current_round,
                    )
                    return
                target = self._reached_target(self.accuracy)
                if target is not None:
                    logging.warning(
                        "[%s] This run already reached trainer.%s in round %d. "
                        "Change the target to continue it.",
                        self,
                        target,
                        self.current_round,
                    )
                    return
            else:
                self._write_record()

            try:
                if self.disable_clients:
                    logging.info("[%s] Waiting for separately started clients.", self)
                elif Config().is_central_server():
                    # The central server starts leaves once the edges are ready.
                    self._start_clients(
                        as_server=True,
                        edge_server=edge_server,
                        edge_client=edge_client,
                        trainer=trainer,
                    )
                else:
                    self._start_clients()

                with _startup_task(loop, self._periodic(self.periodic_interval)):
                    if not Config().args.resume and hasattr(
                        Config().server, "random_seed"
                    ):
                        seed = Config().server.random_seed
                        logging.info(
                            "Setting the random seed for selecting clients: %s", seed
                        )
                        random.seed(seed)
                        self.prng_state = random.getstate()
                    self.start()
            except BaseException:
                for worker in self._workers:
                    if worker.is_alive():
                        worker.terminate()
                raise
            finally:
                for worker in self._workers:
                    worker.join()
                if self._workers and self.request_update:
                    self._delete_saved_epochs()

    def start(self, port: int | None = None) -> None:
        """Starts running the socket.io server."""
        if port is None:
            port = Config().server.port
        with _startup_loop(_current_startup_loop()) as (loop, _):
            logging.info(
                "Starting a server at address %s and port %s.",
                Config().server.address,
                port,
            )

            limits = getattr(self, "transport_limits", None)
            if limits is None:
                limits = TransportLimits.from_config()
            self.sio = socketio.AsyncServer(
                ping_interval=self.ping_interval,
                max_http_buffer_size=limits.max_message_bytes,
                ping_timeout=self.ping_timeout,
            )
            self.sio.register_namespace(ServerEvents(namespace="/", plato_server=self))

            if hasattr(Config().server, "s3_endpoint_url"):
                self.s3_client = s3.S3()

            web_module = cast(Any, web)
            app = web_module.Application()
            self.sio.attach(app)
            app.on_shutdown.append(self._shutdown)
            web_module.run_app(
                app,
                host=Config().server.address,
                port=port,
                loop=loop,
            )

            if self._failure is not None:
                raise self._failure

    def _stop(self, error: Exception | None = None) -> None:
        """Leave run_app through aiohttp's shutdown path, preserving the cause."""
        if self._closing:
            return
        self._closing = True
        self._failure = error

        def shutdown() -> None:
            raise web.GracefulExit()

        asyncio.get_running_loop().call_soon(shutdown)

    async def _shutdown(self, app: web.Application) -> None:
        self._closing = True
        if self._device_wait is not None:
            self._device_wait.cancel()
        await self._close_connections()
        await self._require_sio().shutdown()

    async def _reject_client(self, sid: str, reason: str) -> None:
        logging.warning("[%s] Rejecting session %s: %s", self, sid, reason)
        sio = self._require_sio()
        try:
            await sio.emit("client_error", {"message": reason}, room=sid)
        finally:
            await sio.disconnect(sid)

    @property
    def _fixed_ids(self) -> bool:
        return self.disable_clients or Config().is_central_server()

    @property
    def _batched(self) -> bool:
        return not self._fixed_ids and hasattr(Config().trainer, "max_concurrency")

    async def register_client(self, sid: str, client_id: int) -> str | None:
        """Register the connection and return any device session it replaced."""
        if sid in self.clients:
            if self.clients[sid] != client_id:
                raise TransferError("Session is already registered to another client.")
            return
        replaced = None
        if self._fixed_ids:
            first = 1
            last = Config().clients.total_clients
            if Config().is_central_server():
                first = last + 1
                last += Config().algorithm.total_silos
            elif Config().is_edge_server():
                first, last = self.clients_pool[0], self.clients_pool[-1]
            if not first <= client_id <= last:
                raise TransferError(
                    f"Client id must be in the range {first} to {last}."
                )
            replaced = next(
                (old for old, cid in self.clients.items() if cid == client_id), None
            )
            if replaced is not None:
                if not self.disable_clients:
                    raise TransferError(f"Client #{client_id} is already registered.")
                await self._client_disconnected(replaced)
                if self._closing:
                    return replaced

        self.clients[sid] = client_id
        logging.info("[%s] New client with id #%d arrived.", self, client_id)
        if self._device_wait is not None:
            self._device_wait.cancel()
            self._device_wait = None
            await self._select_clients(for_next_batch=True)
            return replaced

        required_launched_clients = self.clients_per_round
        if self._batched:
            required_launched_clients = min(
                Config().trainer.max_concurrency * max(1, Config().gpu_count()),
                self.clients_per_round,
            )

        if (self.current_round == 0 or self.resumed_session) and len(
            self.clients
        ) >= required_launched_clients:
            self.resumed_session = False

            self.training_will_start()
            self.callback_handler.call_event("on_training_will_start", self)

            await self._select_clients()
        return replaced

    def _start_clients(
        self, as_server=False, edge_server=None, edge_client=None, trainer=None
    ):
        """Start local workers, retaining ownership until the run ends."""
        starting_id = 1
        total_processes = Config().clients.per_round
        if as_server:
            total_processes = Config().algorithm.total_silos
            starting_id += Config().clients.total_clients
        elif hasattr(Config().trainer, "max_concurrency"):
            limit = Config().trainer.max_concurrency * max(1, Config().gpu_count())
            if Config().is_central_server():
                limit *= Config().algorithm.total_silos
            total_processes = min(limit, total_processes)

        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)

        for client_id in range(starting_id, total_processes + starting_id):
            port = int(Config().server.port) + client_id if as_server else None
            logging.info(
                "Starting %s #%d.", "edge server" if as_server else "client", client_id
            )
            worker = mp.Process(
                target=run,
                args=(
                    client_id,
                    port,
                    self.client,
                    edge_server,
                    edge_client,
                    trainer,
                ),
            )
            worker.start()
            self._workers.append(worker)

    def _delete_saved_epochs(self) -> None:
        """Delete the epochs that workers saved for urgent requests.

        A worker cannot do this for all of its clients, because another worker may
        have taken one over.
        """
        for path in Path(Config().params["model_path"]).iterdir():
            if snapshot_details(path.name) is not None:
                path.unlink(missing_ok=True)

    async def _close_connections(self):
        """Closes all socket.io connections after training completes."""
        for sid in self._inbound_transfers.keys() | self._completed_transfers.keys():
            self._clear_inbound_transfer(sid)
        self._session_assignments.clear()
        self._queued_payload_bytes.clear()
        self.reported_clients.clear()
        # A connected device may still be waiting to register behind the last round.
        sio = self._require_sio()
        for sid, _ in sio.manager.get_participants("/", None):
            if sid in self.clients:
                logging.info("Closing the connection to client #%d.", self.clients[sid])
            await sio.disconnect(sid)
        self.clients.clear()

    async def _select_clients(self, for_next_batch=False):
        """Select logical clients, then route each assignment to one free session."""
        if not for_next_batch:
            # The context would otherwise keep the last round's payloads alive.
            self.updates = self.context.updates = []
            self.current_round += 1
            self.round_start_wall_time = self.wall_time
            self.trained_clients.clear()
            logging.info(
                fonts.colourize(
                    f"\n[{self}] Starting round {self.current_round}/{Config().trainer.rounds}."
                )
            )

        idle = [sid for sid in self.clients if sid not in self._session_assignments]
        sessions = {self.clients[sid]: sid for sid in idle} if self._fixed_ids else {}
        if not for_next_batch or self.disable_clients:
            if not Config().is_edge_server():
                self.clients_pool = (
                    list(self.clients.values())
                    if self._fixed_ids
                    else list(range(1, 1 + self.total_clients))
                )

            busy = set(self.training_clients)
            if self.asynchronous_mode and self.simulate_wall_time:
                busy.update(info[1] for info in self.reported_clients)
            pool = [client for client in self.clients_pool if client not in busy]
            count = self.clients_per_round - len(busy)
            if self._fixed_ids:
                pool = [client for client in pool if client in sessions]
            if not self._batched:
                count = min(count, len(idle))
            count = min(count, len(pool))
            self.selected_clients = (
                self.choose_clients(pool, count) if count > 0 else []
            )
            self.current_reported_clients = {}
            self.current_processed_clients = {}
            if not self.simulate_wall_time:
                self.reported_clients = []

        if not self.selected_clients:
            if self.disable_clients and not self.training_clients:
                if self.reported_clients:
                    await self._process_clients(self.reported_clients[0])
                else:
                    self._wait_for_device()
            return

        selected = self.selected_clients
        if self._batched:
            selected = self._next_batch(len(idle))
            self.trained_clients.extend(selected)
        elif self._fixed_ids:
            idle = [sessions[client_id] for client_id in selected]

        for sid, client_id in zip(idle, selected):
            self.selected_client_id = client_id
            self._assign_client(sid, client_id)
            self.training_clients[client_id] = {
                "id": client_id,
                "starting_round": self.current_round,
                "start_time": self.round_start_wall_time,
                "update_requested": False,
            }
            await self._send_assignment(sid, client_id)

        self.clients_selected(self.selected_clients)
        self.callback_handler.call_event(
            "on_clients_selected", self, self.selected_clients
        )

    def _next_batch(self, available: int) -> list[int]:
        gpus = Config().gpu_count()
        if gpus <= 1:
            trained = set(self.trained_clients)
            return [c for c in self.selected_clients if c not in trained][:available]

        # Preserve the simulator's multi-GPU iteration order across batches.
        per_gpu = getattr(Config().trainer, "max_concurrency", available)
        pending = set(self.selected_clients).difference(self.trained_clients)
        selected = []
        for gpu in range(gpus):
            for client_id in pending:
                if len(selected) >= min(available, (gpu + 1) * per_gpu):
                    break
                if client_id % gpus == gpu:
                    selected.append(client_id)
        return selected

    def _wait_for_device(self) -> None:
        logging.warning(
            "[%s] No devices left in round %d. Waiting up to %s seconds.",
            self,
            self.current_round,
            self.device_wait_timeout,
        )
        self._device_wait = asyncio.get_running_loop().call_later(
            self.device_wait_timeout,
            self._stop,
            TimeoutError("Timed out waiting for a device."),
        )

    async def _send_assignment(self, sid: str, selected_client_id: int) -> None:
        logging.info(
            "[%s] Selecting client #%d for training.",
            self,
            selected_client_id,
        )

        server_response = {
            "id": selected_client_id,
            "current_round": self.current_round,
        }
        server_response = self.customize_server_response(
            server_response, client_id=selected_client_id
        )
        server_response["session_id"] = Config.params["session_id"]

        algorithm = self.require_algorithm()
        payload = algorithm.extract_weights()
        payload = self.customize_server_payload(payload)

        if self.comm_simulation:
            logging.info(
                "[%s] Sending the current model to client #%d (simulated).",
                self,
                selected_client_id,
            )

            # First apply outbound processors, if any
            if self.outbound_processor is not None:
                payload = self.outbound_processor.process(payload)

            model_name = (
                Config().trainer.model_name
                if hasattr(Config().trainer, "model_name")
                else "custom"
            )
            checkpoint_root = Config().params["checkpoint_path"]
            payload_filename = checkpoint_path(
                checkpoint_root,
                checkpoint_name(model_name, selected_client_id, suffix=".pkl"),
            )

            with open(payload_filename, "wb") as payload_file:
                pickle.dump(payload, payload_file)

            server_response["payload_filename"] = payload_filename

            payload_size = sys.getsizeof(pickle.dumps(payload)) / 1024**2

            logging.info(
                "[%s] Sending %.2f MB of payload data to client #%d (simulated).",
                self,
                payload_size,
                selected_client_id,
            )

            self.comm_overhead += payload_size

            self.downlink_comm_time[selected_client_id] = payload_size / (
                (self.downlink_bandwidth / 8) / len(self.selected_clients)
            )

        # Send the server response as metadata to the clients (payload to follow)
        await self._require_sio().emit(
            "payload_to_arrive", {"response": server_response}, room=sid
        )

        if not self.comm_simulation:
            # Send the server payload to the client
            logging.info(
                "[%s] Sending the current model to client #%d.",
                self,
                selected_client_id,
            )

            await self._send(sid, payload, selected_client_id)

    def choose_clients(self, clients_pool, clients_count):
        """Chooses a subset of clients to participate in each round."""
        assert clients_count <= len(clients_pool)

        if type(self).choose_clients is not Server.choose_clients:
            raise RuntimeError(
                "Custom choose_clients overrides should use the strategy API."
                " Please update the subclass to call `_select_clients_with_strategy`."
            )

        return self._select_clients_with_strategy(clients_pool, clients_count)

    def _select_clients_with_strategy(self, clients_pool, clients_count):
        """Delegate client selection to the configured strategy."""
        self.context.current_round = self.current_round
        self.context.state["prng_state"] = self.prng_state

        selected_clients = self.client_selection_strategy.select_clients(
            clients_pool, clients_count, self.context
        )

        # Asynchronous runs on the simulated clock process even one reply.
        # On the real clock, clients still training count toward the minimum.
        required = clients_count
        if self.disable_clients:
            # The round can finish with a client that still trains or has replied.
            required = 0 if self.training_clients or self.reported_clients else 1
        elif self.asynchronous_mode and self.simulate_wall_time:
            required = 1
        elif self.asynchronous_mode:
            required = min(
                clients_count, self.minimum_clients - len(self.training_clients)
            )
        if len(selected_clients) < required:
            raise RuntimeError(
                f"{type(self.client_selection_strategy).__name__} selected "
                f"{len(selected_clients)} of {clients_count} requested clients. "
                f"Round {self.current_round} needs at least {required}."
            )

        # Update PRNG state from context
        self.prng_state = self.context.state["prng_state"]

        # Call strategy hook
        self.client_selection_strategy.on_clients_selected(
            selected_clients, self.context
        )

        return selected_clients

    @property
    def _debug(self) -> bool:
        return getattr(getattr(Config(), "general", None), "debug", True)

    async def _run_round_action(self, action, *args) -> Any:
        """Serialize round transitions while allowing independent uploads."""
        async with self._round_lock:
            if not self._closing:
                return await action(*args)

    async def _periodic(self, periodic_interval):
        """Runs _periodic_task() periodically on the server. The time interval between
        its execution is defined in 'server:periodic_interval'.
        """
        while not self._closing:
            try:
                await self._run_round_action(self._periodic_task)
            except Exception as exc:
                self._stop(exc)
                return
            await asyncio.sleep(periodic_interval)

    async def _periodic_task(self):
        """A periodic task that is executed from time to time, determined by
        'server:periodic_interval' with a default value of 5 seconds, in the configuration.
        """
        if (
            self._debug
            or not self.current_round
            or self.resumed_session
            or Config().is_central_server()
        ):
            for worker in self._workers:
                if worker.exitcode is not None:
                    raise RuntimeError(
                        f"Worker {worker.pid} disconnected "
                        f"(exit code {worker.exitcode})."
                    )
        await self.periodic_task()

        # If we are operating in asynchronous mode, aggregate the model updates received so far.
        if self.asynchronous_mode and not self.simulate_wall_time:
            # Is there any training clients who are currently training on models that are too
            # `stale,` as defined by the staleness threshold?
            for __, client_data in self.training_clients.items():
                # The client is still working at an early round, early enough to stop the
                # aggregation process as determined by 'staleness'
                client_staleness = self.current_round - client_data["starting_round"]
                if client_staleness > self.staleness_bound:
                    logging.info(
                        "[%s] Client %s is still working at round %s, which is "
                        "beyond the staleness bound %s compared to the current round %s. "
                        "Nothing to process.",
                        self,
                        client_data["id"],
                        client_data["starting_round"],
                        self.staleness_bound,
                        self.current_round,
                    )

                    return

            if len(self.updates) >= self.minimum_clients:
                logging.info(
                    "[%s] %d client report(s) received in asynchronous mode. Processing.",
                    self,
                    len(self.updates),
                )
                await self._finish_round()
            else:
                logging.info(
                    "[%s] No sufficient number of client reports have been received. "
                    "Nothing to process.",
                    self,
                )

    async def _send_in_chunks(self, data, sid, client_id) -> None:
        """Sends a bytes object in fixed-sized chunks to the client."""
        step = 1024**2
        chunks = [data[i : i + step] for i in range(0, len(data), step)]

        for chunk in chunks:
            await self._require_sio().emit("chunk", {"data": chunk}, room=sid)

        await self._require_sio().emit("payload", {"id": client_id}, room=sid)

    async def _send(self, sid, payload, client_id) -> None:
        """Sends a new data payload to the client using either S3 or socket.io."""
        # First apply outbound processors, if any
        if self.outbound_processor is not None:
            payload = self.outbound_processor.process(payload)

        metadata = {"id": client_id}

        if self.s3_client is not None:
            s3_key = f"server_payload_{client_id}_{self.current_round}_{uuid4().hex}"
            self.s3_client.send_to_s3(s3_key, payload)
            data_size = sys.getsizeof(pickle.dumps(payload))
            metadata["s3_key"] = s3_key
        else:
            data_size = 0

            if isinstance(payload, list):
                for data in payload:
                    _data = pickle.dumps(data)
                    await self._send_in_chunks(_data, sid, client_id)
                    data_size += sys.getsizeof(_data)

            else:
                _data = pickle.dumps(payload)
                await self._send_in_chunks(_data, sid, client_id)
                data_size = sys.getsizeof(_data)

        await self._require_sio().emit("payload_done", metadata, room=sid)

        logging.info(
            "[%s] Sent %.2f MB of payload data to client #%d.",
            self,
            data_size / 1024**2,
            client_id,
        )

        self.comm_overhead += data_size / 1024**2

    def _clear_inbound_transfer(self, sid: str) -> None:
        transfer = self._inbound_transfers.pop(sid, None)
        if transfer is not None:
            transfer.close()
        self.reports.pop(sid, None)
        self.client_chunks.pop(sid, None)
        self.client_payload.pop(sid, None)
        self._completed_transfers.pop(sid, None)

    def _complete_inbound_transfer(self, sid: str, transfer_id: object) -> None:
        """Keep completed values available to completion hooks until they are used."""
        self._inbound_transfers.pop(sid).close()
        self._completed_transfers[sid] = transfer_id

    def _assign_client(self, sid: str, client_id: int) -> None:
        """Bind a worker to the logical client in a server-issued request."""
        if sid not in self.clients:
            raise ValueError("Cannot assign an unregistered session.")
        if sid in self._session_assignments:
            raise RuntimeError("Session already has an active assignment.")
        if self._fixed_ids and self.clients[sid] != client_id:
            raise RuntimeError("Assignment conflicts with the registered client id.")
        self._clear_inbound_transfer(sid)
        self._session_assignments[sid] = client_id

    def _check_session(self, sid: str, client_id: int | None = None) -> int:
        assigned = self._session_assignments.get(sid)
        if (
            assigned is None
            or sid not in self.clients
            or assigned not in self.training_clients
            or (client_id is not None and assigned != client_id)
        ):
            raise TransferError(
                "Session does not match a current logical client assignment."
            )
        return assigned

    def _require_transfer(
        self, sid: str, client_id: int | None = None
    ) -> InboundTransfer:
        self._check_session(sid, client_id)
        transfer = self._inbound_transfers.get(sid)
        if transfer is None:
            raise TransferError("Session has no active report/payload transfer.")
        try:
            transfer.check_active()
        except ValueError:
            self._clear_inbound_transfer(sid)
            raise
        return transfer

    def _reserve_inbound_bytes(self, sid: str, count: int) -> None:
        buffered = self._buffered_inbound_bytes()
        if buffered + count > self.transport_limits.max_buffered_bytes:
            raise TransferError("Server buffered payload byte limit exceeded.")
        self._require_transfer(sid).reserve(count)

    def _buffered_inbound_bytes(self) -> int:
        return sum(t.buffered_bytes for t in self._inbound_transfers.values()) + sum(
            self._queued_payload_bytes.values()
        )

    def _release_processed_payloads(self) -> None:
        """Keep only updates that wait for a later round.

        A server may have filtered `updates`, so it does not list all used ones.
        """
        waiting = {info[2].get("transfer_id") for info in self.reported_clients}
        for transfer_id in self._queued_payload_bytes.keys() - waiting:
            del self._queued_payload_bytes[transfer_id]
        for sid, transfer_id in list(self._completed_transfers.items()):
            if transfer_id not in waiting:
                self._clear_inbound_transfer(sid)

    async def _client_report_arrived(self, sid, client_id, report):
        """Upon receiving a report from a client."""
        self._check_session(sid, client_id)
        if sid in self._inbound_transfers:
            raise TransferError(
                "Session already has an incomplete report/payload transfer."
            )
        if (
            not isinstance(report, bytes)
            or len(report) > self.transport_limits.max_report_bytes
        ):
            raise TransferError("Client report exceeds byte limit or is not bytes.")
        buffered = self._buffered_inbound_bytes()
        if buffered + len(report) > self.transport_limits.max_buffered_bytes:
            raise TransferError("Server buffered payload byte limit exceeded.")
        parsed_report = load_pickle(report)
        if getattr(parsed_report, "client_id", None) != client_id:
            raise TransferError("Report client identity does not match its assignment.")

        def expire() -> None:
            self._clear_inbound_transfer(sid)
            message = "Client payload transfer timed out."
            if self.sio is not None:
                asyncio.create_task(self._reject_client(sid, message))
            else:
                logging.warning("[%s] %s", self, message)

        transfer = InboundTransfer(self.transport_limits, expire)
        transfer.report_bytes = len(report)
        self._inbound_transfers[sid] = transfer
        self.reports[sid] = parsed_report
        self.client_payload[sid] = None
        self.client_chunks[sid] = transfer.chunks

        if self.comm_simulation:
            model_name = (
                Config().trainer.model_name
                if hasattr(Config().trainer, "model_name")
                else "custom"
            )
            checkpoint_root = Config().params["checkpoint_path"]
            payload_filename = checkpoint_path(
                checkpoint_root,
                checkpoint_name(model_name, "client", client_id, suffix=".pkl"),
            )
            try:
                size = os.path.getsize(payload_filename)
                self._reserve_inbound_bytes(sid, size)
                with open(payload_filename, "rb") as payload_file:
                    raw = payload_file.read(size + 1)
                if len(raw) != size:
                    raise TransferError("Simulated payload changed during transfer.")
                self.client_payload[sid] = load_pickle(raw)
            except Exception:
                self._clear_inbound_transfer(sid)
                raise

            payload_size = (
                sys.getsizeof(pickle.dumps(self.client_payload[sid])) / 1024**2
            )

            logging.info(
                "[%s] Received %.2f MB of payload data from client #%d (simulated).",
                self,
                payload_size,
                client_id,
            )

            self.comm_overhead += payload_size

            self.uplink_comm_time[client_id] = payload_size / (
                self.uplink_bandwidth / 8
            )

            transfer.timer.cancel()
            await self._run_round_action(self.process_client_info, client_id, sid)

    async def _client_chunk_arrived(self, sid, data) -> None:
        """Upon receiving a chunk of data from a client."""
        transfer = self._require_transfer(sid)
        try:
            buffered = self._buffered_inbound_bytes()
            if (
                isinstance(data, bytes)
                and buffered + len(data) > self.transport_limits.max_buffered_bytes
            ):
                raise TransferError("Server buffered payload byte limit exceeded.")
            transfer.append(data)
        except Exception:
            self._clear_inbound_transfer(sid)
            raise

    async def _client_payload_arrived(self, sid, client_id):
        """Upon receiving a portion of the payload from a client."""
        transfer = self._require_transfer(sid, client_id)
        try:
            self.client_payload[sid] = transfer.commit()
        except Exception:
            self._clear_inbound_transfer(sid)
            raise

    async def _client_payload_done(self, sid, client_id, s3_key=None):
        """Upon receiving all the payload from a client, either via S3 or socket.io."""
        transfer = self._require_transfer(sid, client_id)
        try:
            if s3_key is None:
                self.client_payload[sid] = transfer.finish()
            else:
                server_id = Config().args.id if Config().is_edge_server() else 0
                assigned_round = self.training_clients[client_id]["starting_round"]
                validate_s3_key(
                    s3_key, f"client_payload_{client_id}_{server_id}_{assigned_round}"
                )
                if transfer.chunk_count or transfer.part_count:
                    raise TransferError(
                        "S3 payload cannot replace an active socket payload."
                    )
                if self.s3_client is None:
                    raise TransferError("S3 client is not configured for this payload.")
                self.client_payload[sid] = await receive_s3_payload(
                    self.s3_client,
                    s3_key,
                    transfer,
                    lambda count: self._reserve_inbound_bytes(sid, count),
                )
            payload_size = transfer.byte_count
        except (ClientError, TimeoutError) as exc:
            self._clear_inbound_transfer(sid)
            raise TransferError("S3 payload transfer failed.") from exc
        except BaseException:
            self._clear_inbound_transfer(sid)
            raise

        logging.info(
            "[%s] Received %.2f MB of payload data from client #%d.",
            self,
            payload_size / 1024**2,
            client_id,
        )

        self.comm_overhead += payload_size / 1024**2

        transfer.timer.cancel()
        await self._run_round_action(self.process_client_info, client_id, sid)

    async def process_client_info(self, client_id, sid):
        """Processes the received metadata information from a reporting client."""
        self._check_session(sid, client_id)
        if self.inbound_processor is not None:
            try:
                self.client_payload[sid] = self.inbound_processor.process(
                    self.client_payload[sid]
                )
            except Exception as exc:
                logging.exception(
                    "[%s] Inbound processor failed for client #%d.", self, client_id
                )
                raise TransferError("Failed to decode the client payload.") from exc

        report = self.reports[sid]
        if report.client_id != client_id:
            raise TransferError(
                "Report client identity no longer matches its assignment."
            )

        if self.comm_simulation:
            report.comm_time = 0
            if getattr(Config().clients, "compute_comm_time", False):
                report.comm_time = (
                    self.downlink_comm_time[client_id]
                    + self.uplink_comm_time[client_id]
                )

        start_time = self.training_clients[client_id]["start_time"]
        starting_round = self.training_clients[client_id]["starting_round"]
        try:
            if not self.comm_simulation:
                report.comm_time = time.time() - report.comm_time
            finish_time = (
                report.training_time
                + report.processing_time
                + report.comm_time
                + start_time
            )
            if Config().is_central_server():
                self.comm_overhead += report.edge_server_comm_overhead
        except (TypeError, AttributeError) as exc:
            raise TransferError("Invalid timing data in the client report.") from exc

        transfer_id = object()
        client_info = (
            finish_time,  # sorted by the client's finish time
            client_id,  # in case two or more clients have the same finish time
            {
                "client_id": client_id,
                "sid": sid,
                "starting_round": starting_round,
                "start_time": start_time,
                "report": report,
                "payload": self.client_payload[sid],
                "transfer_id": transfer_id,
            },
        )

        if self.asynchronous_mode and self.simulate_wall_time:
            heapq.heappush(self.reported_clients, client_info)
        self.current_reported_clients[client_id] = True
        del self.training_clients[client_id]

        self._queued_payload_bytes[transfer_id] = self._inbound_transfers[
            sid
        ].buffered_bytes
        self._session_assignments.pop(sid, None)
        self._complete_inbound_transfer(sid, transfer_id)

        await self._process_clients(client_info)

    # pylint: disable=unused-argument
    def should_request_update(
        self, client_id, start_time, finish_time, client_staleness, report
    ):
        """Determines if an explicit request for model update should be sent to the client."""
        return client_staleness > self.staleness_bound and finish_time > self.wall_time

    async def _process_clients(self, client_info):
        """Determines whether it is time to process the client reports and
        proceed with the aggregation process.

        When in asynchronous mode, additional processing is needed to simulate
        the wall clock time.
        """
        # In asynchronous mode with simulated wall clock time, we need to extract
        # the minimum number of clients from the list of all reporting clients, and then
        # proceed with report processing and replace these clients with a new set of
        # selected clients
        if (
            self.asynchronous_mode
            and self.simulate_wall_time
            and len(self.current_reported_clients) >= len(self.selected_clients)
        ):
            # Step 1: Sanity checks to see if there are any stale clients; if so, send them
            # an urgent request for model updates at the current simulated wall clock time
            if self.request_update:
                # We should not proceed with further processing if there are outstanding requests
                # for urgent client updates
                for __, client_data in self.training_clients.items():
                    if client_data["update_requested"]:
                        return

                requests = []
                for client_info in list(self.reported_clients):
                    client = client_info[2]
                    client_staleness = self.current_round - client["starting_round"]

                    if (
                        self.should_request_update(
                            client_id=client["client_id"],
                            start_time=client["start_time"],
                            finish_time=client_info[0],
                            client_staleness=client_staleness,
                            report=client["report"],
                        )
                        and not client["report"].update_response
                    ):
                        # Sending an urgent request to the client for a model update at the
                        # currently simulated wall clock time
                        client_id = client["client_id"]
                        sid = client["sid"]
                        # Retain other reports from this worker until its current
                        # urgent response completes. Distinct workers remain concurrent.
                        # Keep disconnected workers' completed reports for
                        # chronological aggregation; they cannot be refreshed.
                        if sid in self._session_assignments or sid not in self.clients:
                            continue

                        logging.info(
                            "[Server #%s] Requesting urgent model update from client #%s.",
                            os.getpid(),
                            client_id,
                        )

                        # Remove the client information from the list of reporting clients since
                        # this client will report again soon with another model update upon
                        # receiving the request from the server
                        self.reported_clients.remove(client_info)
                        heapq.heapify(self.reported_clients)
                        self._queued_payload_bytes.pop(client.get("transfer_id"), None)

                        self.training_clients[client_id] = {
                            "id": client_id,
                            "starting_round": client["starting_round"],
                            "start_time": client["start_time"],
                            "update_requested": True,
                        }

                        self._assign_client(sid, client_id)

                        requests.append((sid, client_id, client["start_time"]))

                # Establish all distinct-worker assignments before yielding to any
                # response. Each deferred same-worker report stays in the valid heap.
                for sid, client_id, start_time in requests:
                    await self._require_sio().emit(
                        "request_update",
                        {
                            "client_id": client_id,
                            "time": self.wall_time - start_time,
                        },
                        room=sid,
                    )

                # If an urgent request was sent, we will wait until the client gets back to proceed
                # with aggregation.
                if requests:
                    return

            # Step 2: Processing clients in chronological order of finish times in wall clock time
            available = (
                len(self.reported_clients)
                if self.disable_clients
                else len(self.current_reported_clients)
            )
            for __ in range(min(available, self.minimum_clients)):
                # Extract a client with the earliest finish time in wall clock time
                client_info = heapq.heappop(self.reported_clients)
                client = client_info[2]

                # Removing from the list of current reporting clients as well, if needed
                self.current_processed_clients[client["client_id"]] = True

                # Update the simulated wall clock time to be the finish time of this client
                self.wall_time = max(self.wall_time, client_info[0])

                # Add the report and payload of the extracted reporting client into updates
                logging.info(
                    "[Server #%s] Adding client #%s to the list of clients for aggregation.",
                    os.getpid(),
                    client["client_id"],
                )

                client_staleness = self.current_round - client["starting_round"]
                self.updates.append(
                    SimpleNamespace(
                        client_id=client["client_id"],
                        report=client["report"],
                        payload=client["payload"],
                        transfer_id=client.get("transfer_id"),
                        staleness=client_staleness,
                    )
                )

            # Step 3: Processing stale clients that exceed a staleness threshold

            # If there are more clients in the list of reporting clients that violate the
            # staleness bound, the server needs to wait for these clients even when the minimum
            # number of clients has been reached, by simply advancing its simulated wall clock
            # time ahead to include the remaining clients, until no stale clients exist
            possibly_stale_clients = []

            # Is there any reporting clients who are currently training on models that are too
            # `stale,` as defined by the staleness threshold? If so, we need to advance the wall
            # clock time until no stale clients exist in the future
            for __ in range(0, len(self.reported_clients)):
                # Extract a client with the earliest finish time in wall clock time
                client_info = heapq.heappop(self.reported_clients)
                heapq.heappush(possibly_stale_clients, client_info)

                if (
                    client_info[2]["starting_round"]
                    < self.current_round - self.staleness_bound
                ):
                    for __ in range(0, len(possibly_stale_clients)):
                        stale_client_info = heapq.heappop(possibly_stale_clients)
                        # Update the simulated wall clock time to be the finish time of this client
                        self.wall_time = max(self.wall_time, stale_client_info[0])
                        client = stale_client_info[2]

                        # Add the report and payload of the extracted reporting client into updates
                        logging.info(
                            "[Server #%s] Adding client #%s to the list of clients for "
                            "aggregation.",
                            os.getpid(),
                            client["client_id"],
                        )

                        client_staleness = self.current_round - client["starting_round"]
                        self.updates.append(
                            SimpleNamespace(
                                client_id=client["client_id"],
                                report=client["report"],
                                payload=client["payload"],
                                transfer_id=client.get("transfer_id"),
                                staleness=client_staleness,
                            )
                        )

            self.reported_clients = possibly_stale_clients
            logging.info(
                "[Server #%s] Aggregating %s clients in total.",
                os.getpid(),
                len(self.updates),
            )

            await self._finish_round()
            return

        if not self.simulate_wall_time or not self.asynchronous_mode:
            # In both synchronous and asynchronous modes, if we are not simulating the wall clock
            # time, we need to add the client report to the list of updates so far;
            # the same applies when we are running in synchronous mode.
            client = client_info[2]
            client_staleness = self.current_round - client["starting_round"]

            self.updates.append(
                SimpleNamespace(
                    client_id=client["client_id"],
                    report=client["report"],
                    payload=client["payload"],
                    transfer_id=client.get("transfer_id"),
                    staleness=client_staleness,
                )
            )

        if not self.simulate_wall_time:
            # In both synchronous and asynchronous modes, if we are not simulating the wall clock
            # time, it will need to be updated to the real wall clock time
            self.wall_time = time.time()

        if not self.asynchronous_mode and self.simulate_wall_time:
            # In synchronous mode with the wall clock time simulated, in addition to adding
            # the client report to the list of updates, we will also need to advance the wall
            # clock time to the finish time of the reporting client
            client_finish_time = client_info[0]
            self.wall_time = max(client_finish_time, self.wall_time)

            logging.info(
                "[%s] Advancing the wall clock time to %.2f.",
                self,
                self.wall_time,
            )

        # If all updates have been received from selected clients, the aggregation process
        # proceeds regardless of synchronous or asynchronous modes. This guarantees that
        # if asynchronous mode uses an excessively long aggregation interval, it will not
        # unnecessarily delay the aggregation process.
        if len(self.updates) >= self.clients_per_round or (
            self.disable_clients and self.updates and not self.training_clients
        ):
            logging.info(
                "[%s] All %d client report(s) received. Processing.",
                self,
                len(self.updates),
            )
            await self._finish_round()
        elif self._batched and self._batch_complete():
            await self._select_clients(for_next_batch=True)

    def _batch_complete(self) -> bool:
        return max(len(self.updates), len(self.current_reported_clients)) >= len(
            self.trained_clients
        )

    async def _finish_round(self) -> None:
        await self._process_reports()
        self._release_processed_payloads()
        await self.wrap_up()
        if not self._closing:
            await self._select_clients()

    async def _client_disconnected(self, sid):
        """Keep finished updates and release only the lost session's assignment."""
        registered = self.clients.pop(sid, None)
        if registered is None:
            return
        client_id = self._session_assignments.pop(sid, None)
        self._clear_inbound_transfer(sid)
        logging.warning(
            "[%s] Client #%d disconnected. %d clients remain.",
            self,
            registered,
            len(self.clients),
        )
        if client_id is not None:
            self.training_clients.pop(client_id, None)
            self.current_reported_clients.pop(client_id, None)

        if self.disable_clients:
            if client_id is None:
                return
            if client_id in self.selected_clients:
                self.selected_clients.remove(client_id)
            if self.training_clients:
                return
            if self.reported_clients:
                await self._process_clients(self.reported_clients[0])
            elif self.updates:
                await self._finish_round()
            else:
                await self._select_clients(for_next_batch=True)
            return

        if self._debug or not self.clients or not self._batched:
            raise RuntimeError(f"Simulated worker #{registered} disconnected.")

        # In recovery mode, requeue unfinished logical clients on surviving workers.
        if client_id in self.trained_clients:
            self.trained_clients.remove(client_id)
            if self._batch_complete():
                await self._select_clients(for_next_batch=True)
        elif (
            self.asynchronous_mode
            and self.simulate_wall_time
            and self.reported_clients
            and len(self.current_reported_clients) >= len(self.selected_clients)
        ):
            await self._process_clients(self.reported_clients[0])

    def save_to_checkpoint(self) -> None:
        """Save the completed round, then let the record of the run point to it."""
        folder = Config.params["checkpoint_path"]
        filename = self._model_checkpoint(self.current_round)
        logging.info("[%s] Saving the checkpoint to %s/%s.", self, folder, filename)
        self.require_trainer().save_model(filename, folder)
        completed = self._record["round"]
        # More regular rounds continue from the state before the personalization.
        if not self._personalizing:
            completed = self.current_round
            self._save_random_states(completed)
            self.save_extra(completed)

        accuracy = self._measured_accuracy()
        self._write_record(
            round=completed,
            personalized=self._personalizing,
            accuracy=float(accuracy) if math.isfinite(accuracy) else None,
            export_pending=self._end_of_run(accuracy) is not None,
        )
        # Some methods keep a model for each client, so only one round stays.
        current = self.extra_path(completed, "")
        for path in current.parent.glob("extra_*"):
            if not path.name.startswith(current.name):
                path.unlink()

    def save_extra(self, round_number: int) -> None:
        """Save what a method keeps besides the global model, in `extra_path()`."""

    def load_extra(self, round_number: int) -> None:
        """Restore what `save_extra()` saved.

        The server calls this first. An error leaves its model, round and random
        states as they were.
        """

    def extra_path(self, round_number: int, name: str) -> Path:
        """Return the path of a file that belongs to the state after one round."""
        return Path(Config.params["checkpoint_path"], f"extra_{round_number}_{name}")

    def _record_path(self) -> Path:
        return Path(Config.params["checkpoint_path"], "run.json")

    def _method(self) -> list[str | None]:
        """Name the method by its algorithm and by the code that saves its state."""
        hook = type(self).save_extra
        algorithm = getattr(Config().algorithm, "type", None)
        return [algorithm, f"{hook.__module__}.{hook.__qualname__}"]

    def _write_record(self, **changes: Any) -> None:
        """Replace the record in one step, after all files that it refers to."""
        self._record |= {
            "method": self._method(),
            "session_id": Config.params["session_id"],
            **changes,
        }
        path = self._record_path()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._record, indent=2) + "\n")
        os.replace(temporary, path)

    def _resume_from_checkpoint(self) -> None:
        """Continue after the last completed round of the run in this folder."""
        path = self._record_path()
        try:
            record = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            record = None
        if not record or not record["round"]:
            raise SystemExit(
                f"Cannot resume: {path} has no completed round. "
                "Start the run again without --resume."
            )
        saved, method = record.get("method"), self._method()
        if saved != method:
            raise SystemExit(
                f"Cannot resume: {path} is from the method {saved}, but this run "
                f"uses {method}. Resume with the method of that run, or set another "
                "server.checkpoint_path and start without --resume."
            )
        logging.info("[%s] Resuming after round %d.", self, record["round"])
        self.load_extra(record["round"])
        self._record = record
        self.current_round = record["round"]
        self.accuracy = math.nan if record["accuracy"] is None else record["accuracy"]
        Config.params["session_id"] = record["session_id"]

        self._restore_random_states(self.current_round)
        self.require_trainer().load_model(
            self._model_checkpoint(self.current_round), Config.params["checkpoint_path"]
        )
        self.resumed_session = True

    @staticmethod
    def _model_checkpoint(round_number: int) -> str:
        """Return the name of the file with the global model after one round."""
        model_name = getattr(Config().trainer, "model_name", "custom")
        return checkpoint_name(
            "checkpoint", model_name, round_number, suffix=".safetensors"
        )

    @staticmethod
    def _random_state_path(round_number: int) -> Path:
        return Path(
            Config.params["checkpoint_path"], f"random_state_{round_number}.json"
        )

    def _save_random_states(self, round_number: int) -> None:
        """Save NumPy's state and that of the client selection, not global draws."""
        name, keys, *rest = np.random.get_state()
        states = {
            "selection": self.prng_state,
            "numpy": [name, np.asarray(keys).tolist(), *rest],
        }
        self._random_state_path(round_number).write_text(json.dumps(states))

    def _restore_random_states(self, round_number: int) -> None:
        """Restore the random states after one round."""
        states = json.loads(self._random_state_path(round_number).read_text())
        version, internal, gauss = states["selection"]
        self.prng_state = (version, tuple(internal), gauss)
        random.setstate(self.prng_state)
        np.random.set_state(tuple(states["numpy"]))

    @property
    def _personalizing(self) -> bool:
        """Whether this is the final round of a personalized run."""
        return False

    def _last_round(self) -> int:
        """Return the round that ends the run."""
        return Config().trainer.rounds

    def _measured_accuracy(self) -> float:
        """Return this round's accuracy or perplexity, or NaN if nothing was tested."""
        config = Config()
        # A weighted client average with no samples can still be reported as zero.
        server_test = getattr(config.server, "do_test", not config.is_central_server())
        client_test = getattr(config.clients, "do_test", False) or (
            config.is_central_server() and getattr(config.server, "edge_do_test", False)
        )
        measured = server_test or (
            client_test and any(u.report.num_samples > 0 for u in self.updates)
        )
        return self.accuracy if measured and self.accuracy is not None else math.nan

    def _reached_target(self, accuracy: float) -> str | None:
        """Return the name of the target that ends the run, if it is reached."""
        trainer = Config().trainer
        target_accuracy = getattr(trainer, "target_accuracy", None)
        target_perplexity = getattr(trainer, "target_perplexity", None)
        if math.isfinite(accuracy):
            if target_accuracy and accuracy >= target_accuracy:
                return "target_accuracy"
            if target_perplexity and accuracy <= target_perplexity:
                return "target_perplexity"
        return None

    def _end_of_run(self, accuracy: float) -> str | None:
        """Return why the run ends after this round, or None if it goes on."""
        target = self._reached_target(accuracy)
        if target is not None:
            return f"{target.replace('_', ' ').capitalize()} reached."
        if self.current_round >= self._last_round():
            return "Target number of training rounds reached."
        return None

    async def wrap_up(self) -> None:
        """Wraps up when each round of training is done."""
        self.save_to_checkpoint()

        reason = self._end_of_run(self._measured_accuracy())
        if reason is not None:
            logging.info("[%s] %s", self, reason)
            await self._close()

    def _export_model(self) -> None:
        """Save the final model. The record tells whether this is still to be done."""
        self.require_trainer().save_model()
        self._write_record(export_pending=False)

    async def _close(self):
        """Closes the server."""
        logging.info("[%s] Training concluded.", self)
        self._export_model()

        self.server_will_close()
        self.callback_handler.call_event("on_server_will_close", self)

        self._stop()

    def add_callbacks(self, callbacks):
        """Adds a list of callbacks to the server callback handler."""
        self.callback_handler.add_callbacks(callbacks)

    def customize_server_response(self, server_response: dict, client_id) -> dict:
        """Customizes the server response with any additional information."""
        return server_response

    def customize_server_payload(self, payload):
        """Customizes the server payload before sending to the client."""
        return payload

    @abstractmethod
    async def _process_reports(self) -> None:
        """Processes a client report."""

    async def periodic_task(self) -> None:
        """
        Async method called periodically in asynchronous mode.
        """

    def clients_selected(self, selected_clients) -> None:
        """Called after sending each batch, with all IDs selected for the round."""

    def clients_processed(self) -> None:
        """Additional work to be performed after client reports have been processed."""

    def training_will_start(self) -> None:
        """
        Method called before selecting clients for the first round of training.
        """
        if Config().is_central_server() and not self.disable_clients:
            self._start_clients()

    def server_will_close(self) -> None:
        """
        Method called before closing the server.
        """
