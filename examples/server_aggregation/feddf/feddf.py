"""
Entry point for running the FedDF server aggregation example.
"""

from __future__ import annotations

import feddf_server
from feddf_client import FedDFTrainingStrategy

from plato.clients import simple


def main():
    """Launch a Plato training session with the FedDF algorithm."""
    client = simple.Client(training_strategy=FedDFTrainingStrategy())
    server = feddf_server.Server()
    server.run(client)


if __name__ == "__main__":
    main()
