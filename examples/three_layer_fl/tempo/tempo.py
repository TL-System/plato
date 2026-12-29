"""
A federated learning training session using Tempo.
"""

from functools import partial

import tempo_server
from tempo_client import TempoLifecycleStrategy
from tempo_edge import TempoEdgeLifecycleStrategy

from plato.clients import edge, simple


def main():
    """A Plato federated learning training session using the Tempo algorithm."""
    server = tempo_server.Server()
    client = simple.Client(lifecycle_strategy=TempoLifecycleStrategy())
    edge_client = partial(edge.Client, lifecycle_strategy=TempoEdgeLifecycleStrategy())
    server.run(client, tempo_server.Server, edge_client)


if __name__ == "__main__":
    main()
