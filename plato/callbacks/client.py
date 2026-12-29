"""
Defines the ClientCallback class, which is the abstract base class to be subclassed
when creating new client callbacks.

Defines a default callback to print local training progress.
"""

import logging
from abc import ABC


class ClientCallback(ABC):
    """
    The abstract base class to be subclassed when creating new client callbacks.
    """

    # Set this to False if the callback needs the end of the training. Then the client
    # refuses `server.request_update`, which asks for the model of an earlier epoch.
    answers_early = True

    def on_inbound_received(self, client, inbound_processor):
        """
        Event called before inbound processors start to process data.
        """

    def on_inbound_processed(self, client, data):
        """
        Event called when payload was processed by inbound processors.
        """

    def on_outbound_ready(self, client, report, outbound_processor):
        """
        Event called before outbound processors start to process data.
        """


class LogProgressCallback(ClientCallback):
    """
    A callback which prints a message when needed.
    """

    def on_inbound_received(self, client, inbound_processor):
        """
        Event called before inbound processors start to process data.
        """
        logging.info("[%s] Start to process inbound data.", client)

    def on_inbound_processed(self, client, data):
        """
        Event called when payload was processed by inbound processors.
        """
        logging.info("[%s] Inbound data has been processed.", client)

    def on_outbound_ready(self, client, report, outbound_processor):
        """
        Event called before outbound processors start to process data.
        """
        logging.info(
            "[%s] Outbound data is ready to be sent after being processed.", client
        )
