"""Attach the pruning mask to the update before encoding."""

from hermes_processor import SendMaskProcessor

from plato.callbacks.client import ClientCallback


class HermesCallback(ClientCallback):
    """Send the mask of the client whose training just finished."""

    answers_early = False

    def on_outbound_ready(self, client, report, outbound_processor) -> None:
        outbound_processor.set_at_codec(
            SendMaskProcessor(
                client.client_id, client.trainer.context.state["hermes_mask"]
            )
        )
