"""
Implements a Processor to quantize and compress upload models.

Each value is divided by the largest absolute value of its tensor and rounded at
random to one of the two nearest levels, so that the result is right on average.
A value takes 4 bits with up to 8 levels, and 8 bits with up to 128. Tensors with
fewer than two dimensions stay as they are: they are small, and rounding a running
variance of batch normalization to zero breaks a model.

Reference:

Alistarh, D., Grubic, D., Li, J., Tomioka, R., & Vojnovic, M. (2017).
"QSGD: Communication-efficient SGD via gradient quantization and encoding."
Advances in neural information processing systems.

https://proceedings.neurips.cc/paper/2017/file/6c340f25839e6acdc73414517203f5f0-Paper.pdf
"""

import random
from struct import pack
from typing import Any

import torch

from plato.processors import model


def check_level(quantization_level: Any) -> int:
    """Returns a valid number of levels, or raises an error."""
    if not isinstance(quantization_level, int) or not 2 <= quantization_level <= 128:
        raise ValueError(
            "quantization_level must be an integer from 2 to 128, "
            f"not {quantization_level!r}."
        )
    return quantization_level


class Processor(model.Processor):
    """
    Implements a Processor to quantize model parameters with QSGD.
    """

    def __init__(self, quantization_level: int = 64, **kwargs) -> None:
        super().__init__(**kwargs)
        self.quantization_level = check_level(quantization_level)
        self.generator: torch.Generator | None = None

    def _process_layer(self, layer: torch.Tensor) -> Any:
        """Quantizes each individual layer of the model with QSGD."""
        if not layer.is_floating_point() or layer.ndim < 2:
            return layer

        values = layer.detach().cpu().float()
        if not torch.isfinite(values).all():
            raise ValueError("QSGD requires finite tensor values.")
        scale = values.abs().max().item() if values.numel() else 0.0
        values = values / (scale or 1.0) * (self.quantization_level - 1)

        # A generator of its own leaves PyTorch's global random numbers to training.
        # Seed it once: client selection sets `random` back in every round. Seed it
        # here: the server applies `random_seed` after it builds its processors.
        if self.generator is None:
            self.generator = torch.Generator().manual_seed(random.getrandbits(32))
        codes = values.floor()
        codes += torch.rand(values.shape, generator=self.generator) < values - codes
        codes = codes.to(torch.int8).flatten()

        if self.quantization_level <= 8:
            pairs = torch.nn.functional.pad(codes, (0, codes.numel() % 2)).view(-1, 2)
            codes = (pairs[:, 0] << 4) | (pairs[:, 1] & 15)

        header = pack(
            f"!fBB{layer.ndim}I",
            scale,
            self.quantization_level,
            layer.ndim,
            *layer.shape,
        )
        return header + codes.numpy().tobytes()
