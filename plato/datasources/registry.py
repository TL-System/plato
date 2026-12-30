"""
Having a registry of all available classes is convenient for retrieving an instance
based on a configuration at run-time.
"""

import logging

from plato.config import Config
from plato.datasources import (
    cinic10,
    feature,
    femnist,
    huggingface,
    lora,
    purchase,
    texas,
    tiny_imagenet,
    torchvision,
)

registered_datasources = {
    "HuggingFace": huggingface,
    "Torchvision": torchvision,
    "LoRA": lora,
    "CINIC10": cinic10,
    "Purchase": purchase,
    "Texas": texas,
    "TinyImageNet": tiny_imagenet,
    "Feature": feature,
}

registered_partitioned_datasources = {"FEMNIST": femnist}

_datasource_aliases = {
    "STL10": ("Torchvision", {"dataset_name": "STL10"}),
    "MNIST": ("Torchvision", {"dataset_name": "MNIST"}),
    "FashionMNIST": ("Torchvision", {"dataset_name": "FashionMNIST"}),
    "EMNIST": ("Torchvision", {"dataset_name": "EMNIST"}),
    "CIFAR10": ("Torchvision", {"dataset_name": "CIFAR10"}),
    "CIFAR100": ("Torchvision", {"dataset_name": "CIFAR100"}),
    "CelebA": ("Torchvision", {"dataset_name": "CelebA"}),
}


def get_dataset_name() -> str:
    """Return the dataset selected by an alias or by the configured provider."""
    data = Config().data
    alias = _datasource_aliases.get(data.datasource)
    if alias is not None:
        return alias[1]["dataset_name"]
    if data.datasource == "Torchvision" and not hasattr(data, "dataset_name"):
        raise ValueError("The Torchvision datasource requires `dataset_name`.")
    return getattr(data, "dataset_name", data.datasource)


def _provider(name: str):
    """Return the class of a registered data source."""
    for registered in (registered_datasources, registered_partitioned_datasources):
        if name in registered:
            datasource_cls = getattr(registered[name], "DataSource", None)
            if datasource_cls is None:
                raise AttributeError(
                    f"Registered datasource '{name}' lacks a DataSource class."
                )
            return datasource_cls
    raise ValueError(f"No such data source: {name}")


def get(client_id: int = 0, **kwargs):
    """Get the data source with the provided name."""
    if "datasource_name" in kwargs:
        datasource_name = kwargs.pop("datasource_name")
    else:
        datasource_name = Config().data.datasource

    logging.info("Data source: %s", datasource_name)

    if datasource_name in _datasource_aliases:
        target_name, extra_kwargs = _datasource_aliases[datasource_name]
        kwargs = {**extra_kwargs, **kwargs}
        datasource_name = target_name

    provider = _provider(datasource_name)
    if datasource_name not in registered_partitioned_datasources:
        return provider(**kwargs)
    dataset = provider(client_id, **kwargs)
    # Tells a process that plays several clients whose data it holds.
    dataset.client_id = client_id
    return dataset


def get_input_shape():
    """Get the input shape of data source with the provided name."""
    datasource_name = Config().data.datasource

    logging.info("Data source: %s", Config().data.datasource)

    if datasource_name in _datasource_aliases:
        datasource_name = _datasource_aliases[datasource_name][0]

    return _provider(datasource_name).input_shape()
