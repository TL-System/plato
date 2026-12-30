"""
Implementation of the server for the FedEMA.
"""

import logging
import os

from torch import Tensor
from utils import encoder_distance

from plato.config import Config
from plato.servers import fedavg_personalized as personalized_server


class Server(personalized_server.Server):
    """A server for FedEMA method to compute the model divergence."""

    def __init__(
        self, model=None, datasource=None, algorithm=None, trainer=None, callbacks=None
    ):
        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
        )

        # Set the lambda used in the paper
        self.clients_divg_scale: dict[int, float | Tensor] = {
            client_id: 0.0 for client_id in range(1, self.total_clients + 1)
        }

        # Whether to compute the divergence scale adaptively.
        # Use the default one if not provided.
        self.adaptive_divg_scale = (
            False
            if not hasattr(Config().algorithm, "adaptive_divergence_scale")
            else Config().algorithm.adaptive_divergence_scale
        )
        # If the personalized divergence scale is set to be constant
        #   then all clients share the same scale
        if not self.adaptive_divg_scale:
            # must provide the default value in the config file
            default_scale = Config().algorithm.default_divergence_scale
            self.clients_divg_scale = {
                client_id: default_scale for client_id in self.clients_divg_scale
            }

    def weights_aggregated(self, updates):
        """Measure the divergence scale of each client that trained for the first time.

        As in the paper, a client keeps the scale of its first round, however late
        that round is. Until then, its scale is 0.
        """
        new_updates = [
            update
            for update in updates
            if self.clients_divg_scale[update.report.client_id] == 0
        ]

        if self.adaptive_divg_scale and new_updates:
            logging.info("[Server #%d] Computing divergence scales.", os.getpid())

            algorithm_model = getattr(self.algorithm, "model", None)
            if algorithm_model is None:
                raise RuntimeError("FedEMA server requires an algorithm model.")
            tau = getattr(Config().algorithm, "divergence_scale_tau", 0.7)
            for client_update in new_updates:
                client_id = client_update.report.client_id
                distance = encoder_distance(algorithm_model, client_update.payload)
                self.clients_divg_scale[client_id] = tau / distance

    def server_payload(self, client_id: int) -> list:
        """Insert the divergence scale into the server payload."""
        return [super().server_payload(client_id), self.clients_divg_scale[client_id]]
