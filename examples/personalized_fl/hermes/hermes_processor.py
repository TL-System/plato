"""Attach the mask from this client's accepted training result."""

import logging
from typing import Any

from plato.processors import base


class SendMaskProcessor(base.Processor):
    """Send the model and its mask in the server's usual order."""

    def __init__(self, client_id: int, mask: Any, **kwargs) -> None:
        super().__init__(**kwargs)
        self.client_id = client_id
        self.mask = mask

    def process(self, data: Any) -> list[Any]:
        if self.mask is not None:
            logging.info("[Client #%d] Pruning mask attached to payload.", self.client_id)
        return [data, self.mask]
