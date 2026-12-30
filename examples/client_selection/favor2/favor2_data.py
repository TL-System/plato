"""Disjoint pools for practice on the server and training on the clients."""

import numpy as np
import torch

from plato.config import Config
from plato.datasources import torchvision


class DataSource(torchvision.DataSource):
    """Keep only one side of the study's fixed permutation of training images."""

    def __init__(self, *, server: bool = False) -> None:
        super().__init__()
        train = self.get_train_set()
        size = Config().server.get("favor2", {}).get("server_images", 10_000)
        if type(size) is not int or not 0 < size < len(train):
            raise ValueError(
                "server.favor2.server_images must leave images for both the "
                "server and clients."
            )
        order = np.random.default_rng(0).permutation(len(train))
        indices = order[:size] if server else order[size:]
        # A Subset would still ship the full backing dataset to a worker.
        train.data = train.data[indices]
        train.targets = torch.as_tensor(train.targets)[indices]
