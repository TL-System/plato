"""
A federated learning client at edge server of Tempo.
"""

from plato.clients.strategies.edge import EdgeLifecycleStrategy
from plato.config import Config
from plato.servers import workers


class TempoEdgeLifecycleStrategy(EdgeLifecycleStrategy):
    """Lifecycle strategy that updates edge clients' local epochs."""

    def process_server_response(self, context, server_response):
        super().process_server_response(context, server_response)

        local_epoch_list = server_response.get("local_epoch_num")
        if local_epoch_list is None:
            return

        if isinstance(local_epoch_list, list):
            index = workers.edge_ids().index(context.client_id)
            local_epoch_num = local_epoch_list[index]
        else:
            local_epoch_num = local_epoch_list

        Config().trainer = Config().trainer._replace(epochs=local_epoch_num)
