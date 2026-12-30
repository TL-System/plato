"""Bounded runtime transfers for trusted peers and trusted S3 object writers.

These resource limits do not make Python pickle safe for untrusted input.
"""

from __future__ import annotations

import asyncio
import io
import math
import pickle
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp

from plato.config import Config
from plato.utils.checkpoint_paths import checkpoint_name, checkpoint_path


def use_file_transport() -> bool:
    """Only locally launched workers can share the server's checkpoint files."""
    return not getattr(Config().server, "disable_clients", False) and getattr(
        Config().clients, "comm_simulation", True
    )


def payload_megabytes(byte_count: int) -> float:
    """Keep the reported size of one serialized bytes object, including its header."""
    return (byte_count + sys.getsizeof(b"")) / 1024**2


def socket_parts(payload: Any) -> Iterator[bytes]:
    """Encode each part once. Only a list travels as multiple socket messages."""
    for part in payload if isinstance(payload, list) else (payload,):
        yield pickle.dumps(part)


def payload_path(client_id: int, *, upload: bool) -> Path:
    """Path of a simulated transfer between the server and this logical client."""
    model = getattr(Config().trainer, "model_name", "custom")
    parts = (model, "client", client_id) if upload else (model, client_id)
    name = checkpoint_name(*parts, suffix=".pkl")
    return Path(checkpoint_path(Config().params["checkpoint_path"], name))


def write_payload(path: Path, payload: Any) -> float:
    """Write a simulated transfer and measure the bytes just written."""
    with path.open("wb") as stream:
        pickle.dump(payload, stream)
        return payload_megabytes(stream.tell())


def _updates_held() -> int:
    """Return how many client updates this server can hold at once."""
    updates = getattr(Config().clients, "per_round", 1)
    silos = getattr(Config().algorithm, "total_silos", 1)
    if Config().is_central_server():
        updates = silos
    elif Config().is_edge_server():
        # Clients are split evenly, so round up for the largest silo.
        updates = math.ceil(updates / silos)
    return updates


@dataclass(frozen=True)
class TransportLimits:
    """Limits configured in the server section, shared by both socket peers.

    Unless configured, `max_buffered_bytes` grows with the updates a server holds.
    """

    max_report_bytes: int = 1024**2
    max_chunk_bytes: int = 1024**2
    max_payload_bytes: int = 512 * 1024**2
    max_payload_chunks: int = 4096
    max_payload_parts: int = 1024
    max_buffered_bytes: int = 1024**3
    payload_timeout: float = 120.0

    @classmethod
    def from_config(cls, updates: int | None = None) -> TransportLimits:
        """Read the limits for a server that holds `updates` at once."""
        defaults = cls()
        values = {}
        for name in cls.__dataclass_fields__:
            default = getattr(defaults, name)
            if name == "max_buffered_bytes":
                # The two limits it depends on are declared, and checked, before it.
                largest = values["max_payload_bytes"] + values["max_report_bytes"]
                default = max(default, (updates or _updates_held()) * largest)
            value = getattr(Config().server, name, default)
            if name == "payload_timeout":
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"server.{name} must be finite and positive.")
            elif not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"server.{name} must be a positive integer.")
            if value <= 0:
                raise ValueError(f"server.{name} must be positive.")
            values[name] = value
        return cls(**values)

    @property
    def max_message_bytes(self) -> int:
        """Allow Socket.IO framing/base64 overhead on one report or chunk."""
        return 2 * max(self.max_report_bytes, self.max_chunk_bytes) + 65536


class TransferError(ValueError):
    """A peer sent invalid data for the current transfer."""


def validate_s3_key(key: str, prefix: str) -> None:
    """Require the expected assignment and a full transfer ID before reading."""
    if not isinstance(key, str) or not re.fullmatch(
        rf"{re.escape(prefix)}_[0-9a-f]{{32}}", key
    ):
        raise TransferError("S3 payload key does not match the client assignment.")


def load_pickle(data: bytes) -> Any:
    """Decode one complete pickle from a trusted peer, rejecting trailing bytes."""
    stream = io.BytesIO(data)
    try:
        result = pickle.Unpickler(stream).load()
    except Exception as exc:
        raise TransferError("Invalid payload pickle.") from exc
    if stream.read(1):
        raise TransferError("Trailing bytes after payload pickle.")
    return result


def read_payload(
    path: Path, reserve: Callable[[int], None] | None = None
) -> tuple[Any, float]:
    """Check the byte limit before reading a simulated transfer."""
    size = path.stat().st_size
    if reserve is None:
        limits = TransportLimits.from_config()
        if size > min(limits.max_payload_bytes, limits.max_buffered_bytes):
            raise TransferError("Simulated server payload exceeds byte limit.")
    else:
        reserve(size)
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) != size:
        raise TransferError("Simulated payload changed during transfer.")
    return load_pickle(raw), payload_megabytes(size)


class InboundTransfer:
    """Count wire bytes across parts and expire incomplete transfers."""

    def __init__(self, limits: TransportLimits, expire: Callable[[], None]):
        self.limits = limits
        self.chunks: list[bytes] = []
        self.payload: Any = None
        self.byte_count = 0
        self.report_bytes = 0
        self.chunk_count = 0
        self.part_count = 0
        self.closed = False
        loop = asyncio.get_running_loop()
        self.deadline = loop.time() + limits.payload_timeout
        self.timer = loop.call_later(limits.payload_timeout, expire)

    @property
    def buffered_bytes(self) -> int:
        return self.byte_count + self.report_bytes

    def check_active(self) -> None:
        if self.closed or asyncio.get_running_loop().time() >= self.deadline:
            raise TransferError("Payload transfer expired or already completed.")

    def reserve(self, count: int) -> None:
        self.check_active()
        if self.byte_count + count > self.limits.max_payload_bytes:
            raise TransferError("Payload exceeds maximum byte limit.")
        if self.buffered_bytes + count > self.limits.max_buffered_bytes:
            raise TransferError("Payload buffered byte limit exceeded.")
        self.byte_count += count

    def append(self, data: bytes) -> None:
        self.check_active()
        if not isinstance(data, bytes) or not data:
            raise TransferError("Payload chunk must be nonempty bytes.")
        if len(data) > self.limits.max_chunk_bytes:
            raise TransferError("Payload chunk exceeds maximum byte limit.")
        if self.chunk_count >= self.limits.max_payload_chunks:
            raise TransferError("Payload exceeds maximum chunk count.")
        self.reserve(len(data))
        self.chunk_count += 1
        self.chunks.append(data)

    def commit(self) -> Any:
        self.check_active()
        if not self.chunks:
            raise TransferError("Payload part has no chunks.")
        if self.part_count >= self.limits.max_payload_parts:
            raise TransferError("Payload exceeds maximum part count.")
        data = load_pickle(b"".join(self.chunks))
        self.chunks.clear()
        self.part_count += 1
        if self.payload is None:
            self.payload = data
        elif isinstance(self.payload, list):
            self.payload.append(data)
        else:
            self.payload = [self.payload, data]
        return self.payload

    def finish(self) -> Any:
        self.check_active()
        if self.chunks or self.payload is None:
            raise TransferError("Payload completion arrived with incomplete data.")
        return self.payload

    def close(self) -> None:
        self.closed = True
        self.timer.cancel()
        self.chunks.clear()
        self.payload = None


async def receive_s3_payload(
    storage: Any,
    key: str,
    transfer: InboundTransfer,
    reserve: Callable[[int], None],
) -> Any:
    """Read the existing presigned S3 object with a total deadline and byte cap.

    Keep S3's key-prefix and pickle format contract. The synchronous utility's
    unbounded receive_from_s3 is not used by runtime ingress.
    """
    transfer.check_active()
    # The HTTP read enforces the same absolute deadline and reports its own error.
    transfer.timer.cancel()
    prefix = storage.key_prefix.strip("/")
    namespace = prefix + "/"
    object_key = key if not prefix or key.startswith(namespace) else namespace + key
    url = storage.s3_client.generate_presigned_url(
        ClientMethod="get_object",
        Params={"Bucket": storage.bucket, "Key": object_key},
        ExpiresIn=300,
    )
    remaining = transfer.deadline - asyncio.get_running_loop().time()
    transfer.check_active()
    timeout = aiohttp.ClientTimeout(total=remaining)
    # Preserve exact presigned URL escaping; S3 stores uncompressed pickle bytes.
    from yarl import URL

    async with (
        asyncio.timeout_at(transfer.deadline),
        aiohttp.ClientSession(timeout=timeout, auto_decompress=False) as session,
    ):
        async with session.get(URL(url, encoded=True)) as response:
            if response.status != 200:
                raise TransferError(
                    f"S3 payload request failed: status {response.status}."
                )
            length = response.content_length
            if length is not None and (
                length > transfer.limits.max_payload_bytes - transfer.byte_count
            ):
                raise TransferError("S3 payload exceeds maximum byte limit.")
            buffer = bytearray()
            async for chunk in response.content.iter_chunked(64 * 1024):
                reserve(len(chunk))
                buffer.extend(chunk)
            transfer.check_active()
            return load_pickle(bytes(buffer))
