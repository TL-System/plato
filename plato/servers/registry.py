"""Select a server from the current configuration."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from plato.config import Config
from plato.datasources import registry as datasources
from plato.registry import Registry, load_module

if TYPE_CHECKING:
    from plato.servers.base import Server

registered_servers: Registry[Callable[..., Server]] = Registry(
    {
        "fedavg": "plato.servers.fedavg:Server",
        "fedavg_lora": "plato.servers.fedavg:Server",
        "diloco": "plato.servers.diloco:Server",
        "fedavg_cross_silo": "plato.servers.fedavg_cs:Server",
        "fedavg_gan": "plato.servers.fedavg_gan:Server",
        "fedavg_personalized": "plato.servers.fedavg_personalized:Server",
        "fedavg_he": "plato.servers.fedavg_he:Server",
        "pfedgraph": "plato.servers.pfedgraph:Server",
        "split_learning": "plato.servers.split_learning:Server",
    }
)


def get(model=None, algorithm=None, trainer=None):
    """Get an instance of the server."""
    config = Config()
    if hasattr(config.server, "type"):
        server_type = config.server.type
    else:
        server_type = config.algorithm.type

    server_class = registered_servers.get(server_type)
    if server_class is None:
        raise ValueError(
            f"No such server: {server_type}. "
            f"Known servers: {', '.join(registered_servers)}"
        )

    cross_silo = getattr(config.algorithm, "cross_silo", False)
    if (server_type == "fedavg_cross_silo") != cross_silo:
        raise ValueError(
            'Set server.type = "fedavg_cross_silo" and algorithm.cross_silo = true '
            "together. For other built-in servers set algorithm.cross_silo = false."
        )
    datasources.check_dependencies(config.data.get("datasource", ""))
    evaluation = getattr(config, "evaluation", None)
    if evaluation and evaluation.get("type") == "lighteval":
        load_module("lighteval.pipeline")
    logging.info("Server: %s", server_type)
    return server_class(model=model, algorithm=algorithm, trainer=trainer)
