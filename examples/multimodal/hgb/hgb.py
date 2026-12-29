"""
Federated learning with several kinds of input and Hierarchical Gradient Blending.

Reference:

S. Chen and B. Li, "Towards Optimal Multi-Modal Federated Learning on Non-IID Data with
Hierarchical Gradient Blending," in the Proceedings of IEEE INFOCOM 2022.

https://iqua.ece.toronto.edu/papers/schen-infocom22.pdf
"""

import torch
from hgb_client import HGBLifecycleStrategy, HGBTrainingStrategy
from hgb_datasource import DataSource
from hgb_model import Model
from hgb_server import HGBAggregationStrategy, Server
from hgb_trainer import Trainer

from plato.clients import simple
from plato.config import Config


def main():
    """Train a multi-modal model with Hierarchical Gradient Blending."""
    # Runs with different settings start from the same model.
    torch.manual_seed(Config().server.random_seed)
    client = simple.Client(
        model=Model,
        datasource=DataSource,
        trainer=Trainer,
        lifecycle_strategy=HGBLifecycleStrategy(),
        training_strategy=HGBTrainingStrategy(),
    )
    server = Server(
        model=Model,
        datasource=DataSource,
        trainer=Trainer,
        aggregation_strategy=HGBAggregationStrategy(),
    )
    server.run(client)


if __name__ == "__main__":
    main()
