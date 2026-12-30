"""Select a data source module and open it for the requested client."""

import logging
from types import ModuleType

from plato.config import Config
from plato.registry import Registry, check_package

registered_datasources: Registry[ModuleType] = Registry(
    {
        "HuggingFace": "plato.datasources.huggingface",
        "Torchvision": "plato.datasources.torchvision",
        "LoRA": "plato.datasources.lora",
        "CINIC10": "plato.datasources.cinic10",
        "Purchase": "plato.datasources.purchase",
        "Texas": "plato.datasources.texas",
        "TinyImageNet": "plato.datasources.tiny_imagenet",
        "Feature": "plato.datasources.feature",
    }
)

registered_partitioned_datasources: Registry[ModuleType] = Registry(
    {
        "FEMNIST": "plato.datasources.femnist",
    }
)

_datasource_aliases = {
    "STL10": ("Torchvision", {"dataset_name": "STL10"}),
    "MNIST": ("Torchvision", {"dataset_name": "MNIST"}),
    "FashionMNIST": ("Torchvision", {"dataset_name": "FashionMNIST"}),
    "EMNIST": ("Torchvision", {"dataset_name": "EMNIST"}),
    "CIFAR10": ("Torchvision", {"dataset_name": "CIFAR10"}),
    "CIFAR100": ("Torchvision", {"dataset_name": "CIFAR100"}),
    "CelebA": ("Torchvision", {"dataset_name": "CelebA"}),
}


def check_dependencies(name: str) -> None:
    """A server may start the first round without opening its clients' data."""
    if name in _datasource_aliases:
        name = _datasource_aliases[name][0]
    if registered_datasources.is_builtin(name):
        if name in ("HuggingFace", "LoRA"):
            check_package("datasets")
            check_package("transformers")
        elif name in ("Torchvision", "CINIC10", "TinyImageNet"):
            check_package("torchvision")
    elif name == "FEMNIST" and registered_partitioned_datasources.is_builtin(name):
        check_package("torchvision")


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
    known = [
        *registered_datasources,
        *registered_partitioned_datasources,
        *_datasource_aliases,
    ]
    raise ValueError(f"No such data source: {name}. Known sources: {', '.join(known)}")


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
