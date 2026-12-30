"""Run Favor 2 with the stored agent for the selected dataset."""

import hashlib

import torch
from favor2_client import ContactTraining
from favor2_data import DataSource
from favor2_server import Server
from torch import nn

from plato.clients import simple
from plato.config import Config
from plato.models import registry


def start_model() -> nn.Module:
    """Build and identify the exact global model shared by the four methods."""
    torch.manual_seed(Config().server.random_seed)
    model = registry.get()
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    print("START MODEL SHA-256", digest.hexdigest(), flush=True)
    return model


def main() -> None:
    """Contact all clients once, then select one group per FedAvg round."""
    server = Server(model=start_model(), datasource=DataSource)
    client = simple.Client(datasource=DataSource, training_strategy=ContactTraining())
    server.run(client)


if __name__ == "__main__":
    main()
