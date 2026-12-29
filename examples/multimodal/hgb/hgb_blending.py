"""The weights of hierarchical gradient blending, Eq. 13 to 15 of the paper."""

import math
from collections.abc import Iterable, Mapping
from typing import Any

# A change of overfitting below 0.001 is noise in losses of a few dozen samples.
MIN_SQUARED_OVERFITTING = 1e-6


def normalize(weights: Mapping[Any, float]) -> dict[Any, float] | None:
    """Scale weights to a sum of 1. Return None if their sum is 0 or not finite."""
    total = sum(weights.values())
    if not 0 < total < math.inf:  # also catches NaN
        return None
    return {name: weight / total for name, weight in weights.items()}


def blend(
    generalization: Mapping[Any, float], overfitting: Mapping[Any, float]
) -> dict[Any, float] | None:
    """Weigh losses (Eq. 13) or clients (Eq. 14) by delta G / (2 * delta O ** 2)."""
    return normalize(
        {
            # max() keeps a NaN only if it comes first.
            name: max(gain, 0.0)
            / (2 * max(overfitting[name] * overfitting[name], MIN_SQUARED_OVERFITTING))
            for name, gain in generalization.items()
        }
    )


def vote(reported: Iterable[Mapping[str, float]], names: Iterable[str]) -> dict:
    """Add up the clients' weights for each loss (Eq. 15).

    A client reports nothing for a modality that it does not have.
    """
    reported = list(reported)
    votes = {name: sum(z.get(name, 0.0) for z in reported) for name in names}
    total = sum(votes.values())
    return {name: value / total for name, value in votes.items()}
