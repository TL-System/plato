"""
A federated learning client of Tempo.
"""

from plato.clients.strategies import DefaultLifecycleStrategy
from plato.config import Config


class TempoLifecycleStrategy(DefaultLifecycleStrategy):
    """Lifecycle strategy that updates local epochs according to server instructions."""

    def process_server_response(self, context, server_response):
        super().process_server_response(context, server_response)
        local_epoch_num = server_response.get("local_epoch_num")
        if local_epoch_num is None:
            return

        Config().trainer = Config().trainer._replace(epochs=local_epoch_num)
