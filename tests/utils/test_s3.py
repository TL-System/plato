"""Public S3 methods against an isolated, credential-free HTTP service."""

import asyncio
import pickle
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, unquote, urlparse
from xml.sax.saxutils import escape

import pytest
from botocore.exceptions import ClientError

from plato.utils import s3


@pytest.fixture
def service(monkeypatch):
    state = SimpleNamespace(
        objects={},
        calls=Counter(),
        fault=None,
        release=threading.Event(),
        prefixes=[],
        transient_failures=0,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *_args):
            pass

        def respond(self, status, body=b""):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def handle_request(self):
            parsed = urlparse(self.path)
            key = unquote(parsed.path).removeprefix("/bucket/")
            state.calls[(self.command, key)] += 1
            if state.transient_failures:
                state.transient_failures -= 1
                return self.respond(503)
            if state.fault == "stall":
                state.release.wait(4)
            if state.fault == "error":
                return self.respond(503)
            if state.fault == "forbidden":
                return self.respond(403)
            if parsed.path == "/bucket" and self.command == "HEAD":
                return self.respond(200)
            if self.command == "PUT":
                state.objects[key] = self.rfile.read(
                    int(self.headers["Content-Length"])
                )
                return self.respond(200)
            if self.command == "DELETE":
                state.objects.pop(key, None)
                return self.respond(204)
            query = parse_qs(parsed.query)
            if query.get("list-type") == ["2"]:
                prefix = query.get("prefix", [""])[0]
                state.prefixes.append(prefix)
                keys = sorted(key for key in state.objects if key.startswith(prefix))
                offset = int(query.get("continuation-token", ["0"])[0])
                page = keys[offset : offset + 2]
                more = offset + 2 < len(keys)
                contents = "".join(
                    f"<Contents><Key>{escape(key)}</Key></Contents>" for key in page
                )
                token = (
                    f"<NextContinuationToken>{offset + 2}</NextContinuationToken>"
                    if more
                    else ""
                )
                xml = (
                    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                    f"<IsTruncated>{str(more).lower()}</IsTruncated>{contents}{token}"
                    "</ListBucketResult>"
                )
                return self.respond(200, xml.encode())
            if key not in state.objects:
                return self.respond(404)
            return self.respond(200, state.objects[key])

        do_HEAD = handle_request
        do_PUT = handle_request
        do_GET = handle_request
        do_DELETE = handle_request

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(s3, "Config", lambda: SimpleNamespace(server=SimpleNamespace()))
    monkeypatch.setattr(s3.S3, "NETWORK_TIMEOUT", (0.1, 0.1), raising=False)
    monkeypatch.setattr(s3.S3, "MAX_ATTEMPTS", 2, raising=False)
    state.endpoint = f"http://127.0.0.1:{server.server_port}"
    try:
        yield state
    finally:
        state.release.set()
        server.shutdown()
        server.server_close()
        thread.join(2)


def storage(service, prefix=""):
    return s3.S3(
        endpoint=service.endpoint,
        access_key="local-test-key",
        secret_key="local-test-secret",
        bucket="s3://bucket/" + prefix,
    )


@pytest.mark.parametrize("transport", ["file", "s3", "socket"])
def test_count_the_encoded_payload_without_serializing_it_again(
    temp_config, service, transport
):
    from plato.clients.strategies.base import ClientContext
    from plato.clients.strategies.defaults import DefaultCommunicationStrategy
    from plato.servers import fedavg

    class Payload:
        calls = 0

        def __reduce__(self):
            # Encoding the decoded value would give a different byte count.
            self.calls += 1
            return bytes, (4096,)

    async def scenario():
        server = fedavg.Server()
        server.clients = {"worker": 1}
        server.current_round = 1
        server.selected_clients = [1]
        server.training_clients = {1: {"starting_round": 1}}
        server._assign_client("worker", 1)
        client = ClientContext()
        client.client_id = client.current_round = 1
        server.comm_simulation = client.comm_simulation = transport == "file"
        if transport == "s3":
            server.s3_client = client.s3_client = storage(service)
        down, up = Payload(), Payload()
        server.algorithm = SimpleNamespace(extract_weights=lambda: down)
        sio = AsyncMock()
        server.sio = client.sio = sio
        await server._send_assignment("worker", 1)
        assert down.calls == 1
        if transport == "file":
            response = sio.emit.await_args.args[1]["response"]
            raw = Path(response["payload_filename"]).read_bytes()
        elif transport == "s3":
            raw = service.objects[sio.emit.await_args.args[1]["s3_key"]]
        else:
            raw = sio.emit.await_args_list[1].args[1]["data"]
        expected = sys.getsizeof(raw) / 1024**2
        assert server.comm_overhead == expected
        communication = DefaultCommunicationStrategy()
        await communication.send_report_and_payload(
            client, SimpleNamespace(client_id=1), up
        )
        assert up.calls == 1
        if transport == "file":
            server.process_client_info = AsyncMock()
            report = sio.emit.await_args.args[1]["report"]
            await server._client_report_arrived("worker", 1, report)
            assert server.client_payload["worker"] == bytes(4096)
            assert server.comm_overhead == 2 * expected

    asyncio.run(scenario())


def test_personalized_s3_models_survive_other_sends_in_the_same_round(
    temp_config, service
):
    from plato.clients.strategies.base import ClientContext
    from plato.clients.strategies.defaults import DefaultPayloadStrategy
    from plato.servers import pfedgraph

    async def scenario():
        server = pfedgraph.Server()
        server.current_round = 2
        server.comm_simulation = False
        sio = AsyncMock()
        server.sio = sio
        server.s3_client = storage(service)
        client = ClientContext()
        client.comm_simulation = False
        client.s3_client = server.s3_client
        client.current_round = 2
        strategy = DefaultPayloadStrategy()
        transfers = []
        # A local round number can recur at an edge, even for the same client.
        for cid, weight in [(1, 10), (2, 20), (1, 30)]:
            server.client_models[cid] = {"w": weight}
            await server._send_assignment("worker", cid)
            key = sio.emit.await_args.args[1]["s3_key"]
            transfers.append((cid, key, weight))

        for cid, key, weight in transfers:
            client.client_id = cid
            strategy.reset_payload(client)
            payload = await strategy.finalise_inbound_payload(client, cid, s3_key=key)
            assert payload == {"w": weight}
        assert len(service.objects) == 3
        assert sum(service.calls["PUT", key] for _, key, _ in transfers) == 3

        for cid, current_round in [(2, 2), (1, 3)]:
            client.client_id = cid
            client.current_round = current_round
            strategy.reset_payload(client)
            with pytest.raises(ValueError, match="S3 payload key"):
                await strategy.finalise_inbound_payload(
                    client, cid, s3_key=transfers[0][1]
                )

    asyncio.run(scenario())


def test_s3_upload_belongs_to_the_assigned_round_even_at_an_edge(temp_config, service):
    from plato.clients.strategies.base import ClientContext
    from plato.clients.strategies.defaults import DefaultCommunicationStrategy
    from plato.servers import fedavg_cs

    temp_config.algorithm.update(cross_silo=True, total_silos=1)
    temp_config.args.id = 3
    temp_config.args.port = 8227

    async def scenario():
        server = fedavg_cs.Server()
        server.comm_simulation = False
        server.s3_client = storage(service)
        server.clients = {"worker": 1}
        server.training_clients[1] = {"starting_round": 1}
        server._assign_client("worker", 1)
        server.process_client_info = AsyncMock()
        client = ClientContext()
        client.edge_server_id = 3
        client.client_id = client.current_round = 1
        client.comm_simulation = False
        client.sio = SimpleNamespace(emit=AsyncMock())
        client.s3_client = server.s3_client
        strategy = DefaultCommunicationStrategy()
        await strategy.send_payload(client, {"w": 10})
        key = client.sio.emit.await_args.args[1]["s3_key"]
        # The same worker can send a second payload for this assignment.
        report = SimpleNamespace(client_id=1)
        await strategy.send_report_and_payload(client, report, {"w": 20})
        second_key = client.sio.emit.await_args.args[1]["s3_key"]
        assert len(service.objects) == 2

        # A late but valid upload arrives after the server has advanced.
        server.current_round = 2
        await server._client_report_arrived("worker", 1, pickle.dumps(report))
        await server._client_payload_done("worker", 1, second_key)
        assert server.client_payload["worker"] == {"w": 20}
        server._clear_inbound_transfer("worker")
        server.training_clients[1]["starting_round"] = 2
        await server._client_report_arrived("worker", 1, pickle.dumps(report))
        with pytest.raises(ValueError, match="S3 payload key"):
            await server._client_payload_done("worker", 1, key)

    asyncio.run(scenario())


@pytest.mark.parametrize("prefix", ["", "namespace/rounds", "namespace/rounds/"])
def test_put_send_receive_list_delete_use_one_namespace(service, prefix):
    client = storage(service, prefix)
    expected = (prefix.strip("/") + "/" if prefix.strip("/") else "") + "model"
    size = client.send_to_s3("model", {"weight": [1, 2]})
    assert set(service.objects) == {expected}
    assert size == len(service.objects[expected])
    assert client.receive_from_s3("model") == {"weight": [1, 2]}
    assert client.send_to_s3("model", {"weight": [3]}) == 0
    assert client.receive_from_s3("model") == {"weight": [1, 2]}
    client.put_to_s3("model", {"weight": [4]})
    assert client.receive_from_s3("model") == {"weight": [4]}
    assert client.lists() == [expected]
    client.delete_from_s3(client.lists()[0])
    assert service.objects == {}
    client.put_to_s3("model", 5)
    client.delete_from_s3("model")
    assert client.lists() == []


def test_empty_listing_succeeds_without_contents(service):
    client = storage(service, "namespace")
    assert client.lists() == []


def test_all_pages_stay_in_namespace(service):
    client = storage(service, "namespace")
    service.objects = {
        **{f"namespace/{key}": pickle.dumps(key) for key in range(5)},
        "namespace-other/unrelated": b"preserve",
        "elsewhere": b"preserve",
    }
    assert client.lists() == [f"namespace/{key}" for key in range(5)]
    assert service.prefixes == ["namespace/"] * 3


def test_service_errors_do_not_create_or_overwrite_objects(service):
    client = storage(service)
    service.fault = "forbidden"
    with pytest.raises(ClientError):
        client.send_to_s3("model", 1)
    assert not any(method == "PUT" for method, _key in service.calls)
    with pytest.raises(ClientError):
        client.lists()
    with pytest.raises(ClientError):
        storage(service)


@pytest.mark.parametrize("fault", ["stall", "error"])
@pytest.mark.parametrize("operation", ["put", "receive", "list", "delete", "init"])
def test_network_paths_fail_within_deadline(service, fault, operation):
    client = storage(service)
    service.fault = fault
    errors = []

    def invoke():
        try:
            if operation == "init":
                storage(service)
            elif operation == "list":
                client.lists()
            else:
                method = getattr(client, operation + "_from_s3", None)
                if operation == "put":
                    client.put_to_s3("model", 1)
                else:
                    assert callable(method)
                    method("model")
        except Exception as exc:
            errors.append(exc)

    started = time.monotonic()
    worker = threading.Thread(target=invoke, daemon=True)
    worker.start()
    worker.join(2.5)
    try:
        assert not worker.is_alive(), f"{operation} exceeded the 2.5-second deadline"
        assert errors, f"{operation} silently succeeded on {fault}"
        assert time.monotonic() - started < 2.5
        # Finite attempts on actual HTTP paths, including HEAD and DELETE.
        assert max(service.calls.values()) <= 3  # initial successful HEAD + 2 retries
    finally:
        service.release.set()
        worker.join(5)


def test_truncated_pickle_failure_is_visible(service):
    client = storage(service)
    service.objects["model"] = pickle.dumps({"w": 1})[:-1]
    with pytest.raises((pickle.UnpicklingError, EOFError)):
        client.receive_from_s3("model")


def test_successful_transfer_recovers_after_transient_service_error(service):
    client = storage(service)
    service.transient_failures = 1
    client.put_to_s3("model", {"w": [2, 4]})
    assert service.calls[("PUT", "model")] == 2
    service.transient_failures = 1
    assert client.receive_from_s3("model") == {"w": [2, 4]}
    assert service.calls[("GET", "model")] == 2
    service.transient_failures = 1
    assert client.lists() == ["model"]


def test_missing_object_is_distinct_from_service_failure(service):
    client = storage(service)
    with pytest.raises(FileNotFoundError):
        client.receive_from_s3("missing")
