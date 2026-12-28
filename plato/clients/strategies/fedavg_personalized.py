"""Persist private layers independently of the shared model upload."""

from __future__ import annotations

from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.defaults import DefaultPayloadStrategy
from plato.config import Config


class FedAvgPersonalizedPayloadStrategy(DefaultPayloadStrategy):
    """Save local layers before outbound processing."""

    def outbound_ready(self, context: ClientContext, report, outbound_payload) -> None:
        super().outbound_ready(context, report, outbound_payload)
        if getattr(Config().algorithm, "local_layer_names", None):
            context.algorithm.save_local_layers()
