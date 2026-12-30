"""Attach the client's divergence rate to the update before encoding."""

import calibre_processor

from plato.callbacks.client import ClientCallback


class CalibreCallback(ClientCallback):
    """Send the divergence measured at the end of training."""

    answers_early = False

    def on_outbound_ready(self, client, report, outbound_processor) -> None:
        outbound_processor.set_at_codec(
            calibre_processor.AddDivergenceRateProcessor(
                client.client_id, client.trainer
            )
        )
