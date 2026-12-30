"""Decompress an encoded payload."""

from plato.processors import base
from plato.utils.zstd_helpers import get_zstd


class Processor(base.Processor):
    """Undo Zstandard compression before safetensors decoding."""

    def process(self, data: bytes) -> bytes:
        return get_zstd().decompress(data)
