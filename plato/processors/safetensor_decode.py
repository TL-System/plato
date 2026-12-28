"""
Processor that deserialises Safetensors bytes back into nested payloads.
"""

from __future__ import annotations

from typing import Any

from plato.processors import base
from plato.serialization.safetensor import deserialize_tree


class Processor(base.Processor):
    """Decode Safetensors bytes into the payload they were encoded from."""

    def process(self, data: Any) -> Any:
        if data is None:
            return None
        # A sender that lists only other processors, such as pruning, does not encode.
        if not isinstance(data, (bytes, bytearray, memoryview)):
            return data
        return deserialize_tree(data) if len(data) else None
