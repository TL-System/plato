"""Attach the divergence computed by the accepted Calibre run."""

import logging
from collections import OrderedDict

from plato.processors import base


class AddDivergenceRateProcessor(base.Processor):
    """
    Implement a processor for adding the divergence rate to the payload.
    """

    def __init__(self, client_id, trainer, **kwargs) -> None:
        super().__init__(trainer=trainer, **kwargs)
        self.client_id = client_id
        self.divergence_rate = trainer.context.state.get("divergence_rate")

    def process(self, data: OrderedDict):
        """Process the payload by adding the computed divergence rate to the payload."""
        if self.divergence_rate is None:
            raise RuntimeError("Calibre has no divergence for this result.")
        data["divergence_rate"] = self.divergence_rate

        logging.info(
            "[Client #%d] Divergence Rate attached to payload.", self.client_id
        )
        return data
