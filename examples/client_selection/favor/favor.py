"""
Federated learning with Favor client selection (and K-Center / FedAvg baselines).

Reference:

H. Wang, Z. Kaplan, D. Niu, and B. Li, "Optimizing Federated Learning on Non-IID Data
with Reinforcement Learning," in the Proceedings of IEEE INFOCOM 2020.

https://iqua.ece.toronto.edu/papers/hwang-infocom20.pdf
"""

import favor_server
import torch
from favor_data import FavorLifecycleStrategy
from favor_model import Model

from plato.clients import simple
from plato.config import Config


def main() -> None:
    """Run one federated learning session (or one Favor training episode)."""
    seed = getattr(Config().server, "random_seed", None)
    if seed is not None:
        torch.manual_seed(int(seed))

    client = simple.Client(
        model=Model,
        lifecycle_strategy=FavorLifecycleStrategy(),
    )
    server = favor_server.Server(model=Model)
    server.run(client)


if __name__ == "__main__":
    main()
