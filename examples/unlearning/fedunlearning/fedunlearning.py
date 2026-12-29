"""
Federated unlearning allows clients to proactively erase their data from a trained model. The model
will be retrained from scratch during the unlearning process.

This retraining workflow is related to the paper below.

Liu et al., "The Right to be Forgotten in Federated Learning: An Efficient Realization with Rapid
Retraining," in Proc. INFOCOM, 2022.

Reference: https://arxiv.org/abs/2203.07320
"""

import fedunlearning_server
from lib_mia import FedUnlearningReportingStrategy

from plato.clients import simple
from plato.clients.strategies.unlearning import UnlearningLifecycleStrategy


def main():
    """
    Federated unlearning with retraining from scratch.
    """
    client = simple.Client(
        lifecycle_strategy=UnlearningLifecycleStrategy(),
        reporting_strategy=FedUnlearningReportingStrategy(),
    )
    server = fedunlearning_server.Server()
    server.run(client)


if __name__ == "__main__":
    main()
