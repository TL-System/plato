"""Select a sampler for a training or testing partition."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from plato.config import Config
from plato.registry import Registry

if TYPE_CHECKING:
    from plato.samplers.base import Sampler

registered_samplers: Registry[Callable[..., Sampler]] = Registry(
    {
        "iid": "plato.samplers.iid:Sampler",
        "noniid": "plato.samplers.dirichlet:Sampler",
        "mixed": "plato.samplers.mixed:Sampler",
        "orthogonal": "plato.samplers.orthogonal:Sampler",
        "all_inclusive": "plato.samplers.all_inclusive:Sampler",
        "distribution_noniid": "plato.samplers.distribution_noniid:Sampler",
        "label_quantity_noniid": "plato.samplers.label_quantity_noniid:Sampler",
        "mixed_label_quantity_noniid": (
            "plato.samplers.mixed_label_quantity_noniid:Sampler"
        ),
        "sample_quantity_noniid": "plato.samplers.sample_quantity_noniid:Sampler",
    }
)


def get(datasource, client_id, testing=False, **kwargs):
    """Get an instance of the sampler."""
    sampler_type = (
        kwargs["sampler_type"]
        if "sampler_type" in kwargs
        else Config().data.testset_sampler
        if testing and hasattr(Config().data, "testset_sampler")
        else Config().data.sampler
    )
    if testing:
        logging.info("[Client #%d] Test set sampler: %s", client_id, sampler_type)
    else:
        logging.info("[Client #%d] Sampler: %s", client_id, sampler_type)

    sampler = registered_samplers.get(sampler_type)
    if sampler is None:
        raise ValueError(
            f"No such sampler: {sampler_type}. "
            f"Known samplers: {', '.join(registered_samplers)}"
        )
    return sampler(datasource, client_id, testing=testing)
