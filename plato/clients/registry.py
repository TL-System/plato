"""Build a registered or fully qualified client with its supported arguments."""

from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from plato.config import Config
from plato.registry import Registry

if TYPE_CHECKING:
    from plato.clients.base import Client

type ClientFactory = Callable[..., Client]

registered_clients: Registry[ClientFactory] = Registry(
    {
        "simple": "plato.clients.simple:Client",
        "fedavg_personalized": "plato.clients.fedavg_personalized:Client",
        "pfedgraph": "plato.clients.pfedgraph:Client",
        "self_supervised_learning": "plato.clients.self_supervised_learning:Client",
        "split_learning": "plato.clients.split_learning:Client",
        "edge": "plato.clients.edge:Client",
    }
)


def _resolve_external_class(path: str) -> type[Client]:
    """Resolve a dotted-path client class for custom configurations."""
    from plato.clients.base import Client

    module_path, _, class_name = path.rpartition(".")
    if not module_path:
        raise ValueError(
            f"No such client: {path}. Known clients: {', '.join(registered_clients)}. "
            "Custom client types must be provided as a "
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
        factory = _resolve_external_class(client_type)
        registered_clients[client_type] = factory

    logging.info("Client: %s", client_type)
    kwargs.update(
        model=model,
        datasource=datasource,
        algorithm=algorithm,
        trainer=trainer,
        callbacks=callbacks,
        trainer_callbacks=trainer_callbacks,
    )
    if not inspect.isclass(factory):
        return factory(**kwargs)
    parameters = inspect.signature(factory.__init__).parameters
    server = parameters.get("server")
    if (
        server is not None
        and server.default is inspect.Parameter.empty
        and kwargs.get("server") is None
    ):
        raise ValueError("Edge client instantiation requires a `server` argument.")
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in parameters}
    instance = factory(**kwargs)
    if getattr(instance, "_composable", None) is None:
        raise RuntimeError(
            f"{factory.__name__} did not configure client strategies. "
            "Call `self.configure_strategies()` after `super().__init__()` in its "
            "constructor or subclass `simple.Client`."
        )
    return instance
