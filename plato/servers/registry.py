"""
The registry for servers that contains framework-agnostic implementations on a
federated learning server.

Having a registry of all available classes is convenient for retrieving an
instance based on a configuration at run-time.
"""

import logging

from plato.config import Config
from plato.servers import (
    diloco,
    fedavg,
    fedavg_cs,
    fedavg_gan,
    fedavg_personalized,
    pfedgraph,
    split_learning,
)

registered_servers = {
    "fedavg": fedavg.Server,
    "fedavg_lora": fedavg.Server,
    "diloco": diloco.Server,
    "fedavg_cross_silo": fedavg_cs.Server,
    "fedavg_gan": fedavg_gan.Server,
    "fedavg_personalized": fedavg_personalized.Server,
    "pfedgraph": pfedgraph.Server,
    "split_learning": split_learning.Server,
}


def get(model=None, algorithm=None, trainer=None):
    """Get an instance of the server."""

    config = Config()
    if hasattr(config.server, "type"):
        server_type = config.server.type
    else:
        server_type = config.algorithm.type

    if server_type == "fedavg_he":
        from plato.servers import fedavg_he

        server_class = fedavg_he.Server
    else:
        server_class = registered_servers.get(server_type)
    if server_class is None:
        raise ValueError(f"No such server: {server_type}")

    cross_silo = getattr(config.algorithm, "cross_silo", False)
    if (server_type == "fedavg_cross_silo") != cross_silo:
        raise ValueError(
            'Set server.type = "fedavg_cross_silo" and algorithm.cross_silo = true '
            "together. For other built-in servers set algorithm.cross_silo = false."
        )
    logging.info("Server: %s", server_type)
    return server_class(model=model, algorithm=algorithm, trainer=trainer)
