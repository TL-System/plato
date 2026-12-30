"""
Client registry for instantiating configured clients.

The registry coordinates known client implementations and validates that each
instance configures its composable strategy stack during initialisation. Custom
subclasses of base.Client call `configure_strategies()` in their constructor.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Callable

from plato.clients import (
    edge,
    fedavg_personalized,
    pfedgraph,
    self_supervised_learning,
    simple,
    split_learning,
)
from plato.clients.base import Client
from plato.config import Config

ClientFactory = Callable[..., Client]


def _factory(cls: type[Client]) -> ClientFactory:
    """Pass only the arguments supported by this client."""
    parameters = inspect.signature(cls.__init__).parameters
    accepts_kwargs = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )

    def factory(**kwargs) -> Client:
        if cls is edge.Client and kwargs.get("server") is None:
            raise ValueError("Edge client instantiation requires a `server` argument.")
        if not accepts_kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k in parameters}
        instance = cls(**kwargs)
        if getattr(instance, "_composable", None) is None:
            raise RuntimeError(
                f"{cls.__name__} did not configure client strategies. "
                "Call `self.configure_strategies()` after `super().__init__()` in its "
                "constructor or subclass `simple.Client`."
            )
        return instance

    return factory


registered_clients: dict[str, ClientFactory] = {
    "simple": _factory(simple.Client),
    "fedavg_personalized": _factory(fedavg_personalized.Client),
    "pfedgraph": _factory(pfedgraph.Client),
    "self_supervised_learning": _factory(self_supervised_learning.Client),
    "split_learning": _factory(split_learning.Client),
    "edge": _factory(edge.Client),
}


def _resolve_external_class(path: str) -> type[Client]:
    """Resolve a dotted-path client class for custom configurations."""
    module_path, _, class_name = path.rpartition(".")
    if not module_path:
        raise ValueError(
            f"No such client: {path}. Custom client types must be provided as a "
            "fully qualified class path."
        )

    module = importlib.import_module(module_path)
    client_cls = getattr(module, class_name)
    if not inspect.isclass(client_cls) or not issubclass(client_cls, Client):
        raise ValueError(f"{path} is not a valid Client subclass.")

    return client_cls


def get(
    model=None,
    datasource=None,
    algorithm=None,
    trainer=None,
    callbacks=None,
    trainer_callbacks=None,
    **kwargs,
) -> Client:
    """Instantiate a client configured by `Config().clients.type`."""
    client_type = getattr(Config().clients, "type", None)
    if client_type is None:
        client_type = getattr(Config().algorithm, "type", "simple")

    factory = registered_clients.get(client_type)

    if factory is None:
        factory = _factory(_resolve_external_class(client_type))
        registered_clients[client_type] = factory

    logging.info("Client: %s", client_type)

    return factory(
        model=model,
        datasource=datasource,
        algorithm=algorithm,
        trainer=trainer,
        callbacks=callbacks,
        trainer_callbacks=trainer_callbacks,
        **kwargs,
    )
