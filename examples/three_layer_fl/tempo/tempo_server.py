"""
A cross-silo federated learning server that tunes
clients' local epoch numbers of each edge server (institution).
"""

from __future__ import annotations

import math

import torch

from plato.config import Config
from plato.servers import fedavg_cs


class Server(fedavg_cs.Server):
    """
    A cross-silo federated learning server that tunes
    clients' local epoch numbers of each edge server.
    """

    def __init__(self):
        super().__init__()

        self.local_epoch_list: list[int] | None = None
        if Config().is_central_server():
            self.local_epoch_list = [Config().trainer.epochs] * self.total_clients

    def customize_server_response(self, server_response: dict, client_id) -> dict:
        """Wraps up generating the server response with any additional information."""
        server_response = super().customize_server_response(
            server_response, client_id=client_id
        )
        if Config().is_central_server():
            server_response["local_epoch_num"] = self.local_epoch_list
        if Config().is_edge_server():
            # At this point, an edge server already updated Config().trainer.epochs
            # to the number received from the central server.
            # Now it passes the new local epochs number to its clients.
            server_response["local_epoch_num"] = Config().trainer.epochs
        return server_response

    def clients_processed(self):
        """Additional work to be performed after client reports have been processed."""
        super().clients_processed()

        if Config().is_central_server():
            self._update_local_epoch_list()

    def _update_local_epoch_list(self) -> None:
        self._compute_local_epoch(self.get_weights_differences())

    def _compute_local_epoch(self, weights_diff_list: list[float | None]) -> None:
        """Apply Eq. 9 to reporting silos, using the first epoch count for gaps."""
        initial = Config().trainer.epochs
        self.local_epoch_list = [initial] * self.total_clients
        reported = [d for d in weights_diff_list if d is not None]
        if not reported or min(reported) == max(reported):
            return

        min_log = math.log(min(reported))
        max_log = math.log(max(reported))
        for index, distance in enumerate(weights_diff_list):
            if distance is None:
                continue
            fraction = (max_log - math.log(distance)) / (max_log - min_log)
            epochs = initial * (1 + 3 * fraction) / 2
            # Discard floating-point noise before taking the ceiling.
            self.local_epoch_list[index] = math.ceil(round(epochs, 12))

    def get_weights_differences(self) -> list[float | None]:
        """Return model distances in silo order, keeping a slot for every silo."""
        distances: list[float | None] = [None] * self.total_clients
        first_silo = Config().clients.total_clients + 1
        for update in self.updates:
            index = int(update.client_id) - first_silo
            distances[index] = self.compute_weights_difference(
                update.payload, update.report.num_samples
            )
        return distances

    def compute_weights_difference(self, local_weights, num_samples):
        """
        Computes the weight difference of an edge server's aggregated model
        and the global model.
        """
        weights_diff = 0.0

        # Extract global model weights
        algorithm = self.require_algorithm()
        global_weights = algorithm.extract_weights()

        for name, local_weight in local_weights.items():
            global_weight = global_weights[name]
            delta = local_weight - global_weight
            delta = delta.float()
            weights_diff += torch.norm(delta).item()

        weights_diff = weights_diff * (num_samples / self.total_samples)

        return weights_diff
