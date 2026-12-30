"""Tests for client registry instantiation behavior."""

from __future__ import annotations

import asyncio

import pytest

from plato import client as launcher
from plato.clients import base, simple
from plato.clients import registry as clients_registry
from plato.config import Config
from tests.test_utils.fakes import BoundaryClient


class ClientAcceptingKwargs(simple.Client):
    """Custom client used to verify registry kwargs propagation."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        trainer_callbacks=None,
        **kwargs,
    ):
        self.extra_kwargs = dict(kwargs)
        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            trainer_callbacks=trainer_callbacks,
        )


@pytest.mark.parametrize(
    "client_type",
    [
        "simple",
        "fedavg_personalized",
        "pfedgraph",
        "self_supervised_learning",
        "split_learning",
        "edge",
    ],
)
def test_launcher_starts_builtin_without_clients_type(
    temp_config, monkeypatch, client_type
):
    del temp_config.clients["type"]
    started = []

    async def start(client):
        started.append((type(client).__module__, client.client_id))

    monkeypatch.setattr(base.Client, "start_client", start)
    if client_type == "edge":
        from plato.servers import fedavg_cs

        def run_edge_loop(self, port):
            loop = asyncio.get_event_loop()
            loop.call_soon(loop.stop)
            loop.run_forever()

        temp_config.algorithm.update(cross_silo=True, total_silos=1, local_rounds=1)
        monkeypatch.setattr(fedavg_cs.Server, "configure", lambda self: None)
        monkeypatch.setattr(fedavg_cs.Server, "start", run_edge_loop)
        launcher.run(3, 8223)
        assert started == [("plato.clients.edge", 3)]
    else:
        temp_config.algorithm.type = client_type
        launcher.run(2, None)
        module = "simple" if client_type == "pfedgraph" else client_type
        assert started == [(f"plato.clients.{module}", 2)]


def test_registry_preserves_kwargs_for_external_clients(temp_config):
    """External clients with ``**kwargs`` should receive custom registry kwargs."""
    client_type = f"{__name__}.ClientAcceptingKwargs"
    Config().clients.type = client_type
    clients_registry.registered_clients.pop(client_type, None)

    try:
        client = clients_registry.get(custom_value=42)
    finally:
        clients_registry.registered_clients.pop(client_type, None)

    assert isinstance(client, ClientAcceptingKwargs)
    assert client.extra_kwargs["custom_value"] == 42


def test_unknown_client_is_named(temp_config):
    Config().clients.type = "missing"
    with pytest.raises(ValueError, match="No such client: missing"):
        clients_registry.get()


def test_edge_client_requires_its_server(temp_config):
    temp_config.clients.type = "edge"
    with pytest.raises(ValueError, match="requires a `server`"):
        clients_registry.get()
    server = object()
    assert clients_registry.get(server=server).server is server


def test_unconfigured_base_client_gets_public_setup_instructions(temp_config):
    client_type = f"{__name__}.BoundaryClient"
    Config().clients.type = client_type
    try:
        with pytest.raises(RuntimeError, match="BoundaryClient.*configure_strategies"):
            clients_registry.get()
    finally:
        clients_registry.registered_clients.pop(client_type, None)


def test_base_client_builds_its_runtime_once(temp_config):
    client = BoundaryClient()
    client.configure_strategies()
    with pytest.raises(RuntimeError, match="already configured"):
        client.configure_strategies()
