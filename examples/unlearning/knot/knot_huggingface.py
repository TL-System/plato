"""
Knot: a clustered aggregation mechanism designed for federated unlearning.
"""

import knot_algorithm
import knot_huggingface_trainer
import knot_server

from plato.clients import simple
from plato.clients.strategies.unlearning import UnlearningLifecycleStrategy


def main():
    """
    Knot: a clustered aggregation mechanism designed for federated unlearning.
    """
    algorithm = knot_algorithm.Algorithm
    trainer = knot_huggingface_trainer.Trainer
    client = simple.Client(
        algorithm=algorithm,
        trainer=trainer,
        lifecycle_strategy=UnlearningLifecycleStrategy(),
    )
    server = knot_server.Server(algorithm=algorithm, trainer=trainer)

    server.run(client)


if __name__ == "__main__":
    main()
