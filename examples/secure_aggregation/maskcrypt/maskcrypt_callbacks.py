"""
Customize the inbound and outbound processors for MaskCrypt clients through callbacks.
"""

from typing import Any

import maskcrypt_utils

from plato.callbacks.client import ClientCallback
from plato.processors import base, model_decrypt, model_encrypt


class ModelEstimateProcessor(base.Processor):
    """
    A client processor used to track the exposed model weights so far.
    """

    def __init__(self, client_id, **kwargs) -> None:
        super().__init__(**kwargs)
        self.client_id = client_id

    def process(self, data: Any) -> Any:
        maskcrypt_utils.update_est(self.client_id, data)

        return data


class MaskCryptCallback(ClientCallback):
    """Decrypt the model in odd rounds and encrypt the agreed weights in even ones."""

    def on_inbound_received(self, client, inbound_processor) -> None:
        if client.current_round % 2:
            inbound_processor.set_at_codec(
                ModelEstimateProcessor(client.client_id, name="MaskCryptModelEstimate"),
                model_decrypt.Processor(
                    client_id=client.client_id,
                    trainer=client.trainer,
                    name="model_decrypt",
                ),
            )
        else:
            inbound_processor.set_at_codec(
                remove=("MaskCryptModelEstimate", "model_decrypt")
            )

    def on_outbound_ready(self, client, report, outbound_processor) -> None:
        if client.current_round % 2:
            outbound_processor.set_at_codec(
                remove=("model_encrypt", "MaskCryptModelEstimate")
            )
        else:
            outbound_processor.set_at_codec(
                model_encrypt.Processor(
                    mask=client.state["maskcrypt"]["final_mask"],
                    client_id=client.client_id,
                    trainer=client.trainer,
                    name="model_encrypt",
                ),
                ModelEstimateProcessor(client.client_id, name="MaskCryptModelEstimate"),
            )
