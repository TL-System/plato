"""Client budgets for model search."""

import random

from plato.config import Config


def client_limits() -> tuple[float, float]:
    """Draw one client's size and compute limits from the checkpointed stream."""
    limits = getattr(Config().parameters, "limitation", None)
    if limits is None or not getattr(limits, "activated", False):
        return 0.0, 0.0
    return (
        random.uniform(limits.min_size, limits.max_size),
        random.uniform(limits.min_flops, limits.max_flops),
    )
