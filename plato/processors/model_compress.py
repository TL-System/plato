"""Compress an encoded payload."""

from plato.processors import base
from plato.utils.zstd_helpers import get_zstd


class Processor(base.Processor):
    """Apply Zstandard after safetensors encoding."""

    def __init__(self, compression_level: int = 1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.compression_level = compression_level

    def process(self, data: bytes) -> bytes:
        return get_zstd().compress(data, self.compression_level)
