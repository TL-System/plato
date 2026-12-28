"""Keep FedEMA's last trained model for each logical client."""

import fedema_processor

from plato.callbacks.client import ClientCallback
from plato.callbacks.server import ClientModelHistory
from plato.config import Config
from plato.serialization.safetensor import serialize_tree


class FedEMACallback(ClientCallback):
    """Share local snapshots across workers for the lifetime of this run."""

    def __init__(self) -> None:
        self.history = ClientModelHistory()

    def on_inbound_received(self, client, inbound_processor) -> None:
        inbound_processor.processors.append(
            fedema_processor.GlobalLocalDivergenceProcessor(
                client.client_id,
                self.history.path_for(client.client_id),
                personalizing=client.current_round > Config().trainer.rounds,
            )
        )

    def on_outbound_ready(self, client, report, outbound_processor) -> None:
        self.history.path_for(client.client_id).write_bytes(
            serialize_tree(client.trainer.model.state_dict())
        )
