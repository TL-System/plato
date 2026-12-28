"""
Implements a Processor to decompress and dequantize upload models.

Each message carries its number of levels, so this side needs no setting.

Reference:

Alistarh, D., Grubic, D., Li, J., Tomioka, R., & Vojnovic, M. (2017).
"QSGD: Communication-efficient SGD via gradient quantization and encoding."
Advances in neural information processing systems.

https://proceedings.neurips.cc/paper/2017/file/6c340f25839e6acdc73414517203f5f0-Paper.pdf
"""

import math
import struct
from typing import Any

import numpy as np
import torch

from plato.processors import model


class Processor(model.Processor):
    """
    Implements a Processor to dequantize model parameters quantized with QSGD.
    """

    def _process_layer(self, layer: Any) -> torch.Tensor:
        """Dequantizes each individual layer of the model."""
        if isinstance(layer, torch.Tensor):
            return layer

        try:
            scale, level, dimensions = struct.unpack_from("!fBB", layer)
            shape = struct.unpack_from(f"!{dimensions}I", layer, 6)
        except struct.error as exc:
            raise ValueError("Truncated QSGD header.") from exc
        if not 2 <= level <= 128 or not math.isfinite(scale) or scale < 0:
            raise ValueError("Invalid QSGD level or scale.")

        numel, offset = math.prod(shape), 6 + 4 * dimensions
        if len(layer) - offset != ((numel + 1) // 2 if level <= 8 else numel):
            raise ValueError("QSGD shape does not match the payload length.")

        codes = np.frombuffer(layer, np.int8, offset=offset)
        if level <= 8:
            # Shifting back to the right restores the sign of the second value.
            codes = np.stack((codes >> 4, codes << 4 >> 4), axis=1).ravel()[:numel]
        largest = level - 1
        if ((codes < -largest) | (codes > largest)).any():
            raise ValueError("QSGD code exceeds the quantization level.")

        # Normalize first, so that no product exceeds the float32 range.
        values = codes / np.float32(largest) * np.float32(scale)
        return torch.from_numpy(values).reshape(shape)
