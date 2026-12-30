"""Customize the processors for each client and round."""

from dummy_processor import DummyProcessor

from plato.callbacks.client import ClientCallback


class CustomizeProcessorCallback(ClientCallback):
    """Apply the dummy processor to the unpacked payload in both directions."""

    def on_inbound_received(self, client, inbound_processor) -> None:
        inbound_processor.set_at_codec(
            DummyProcessor(client.client_id, client.current_round)
        )

    def on_outbound_ready(self, client, report, outbound_processor) -> None:
        outbound_processor.set_at_codec(
            DummyProcessor(client.client_id, client.current_round)
        )
