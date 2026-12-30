"""Federated averaging server specialized for GAN training."""

from typing import cast

from plato.algorithms.fedavg import Algorithm as FedAvg
from plato.algorithms.fedavg_gan import Algorithm as GAN
from plato.config import Config
from plato.servers import fedavg
from plato.servers.strategies.aggregation import FedAvgGanAggregationStrategy


class Server(fedavg.Server):
    """Federated learning server using the GAN-specific aggregation strategy."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        aggregation_strategy=None,
        client_selection_strategy=None,
    ):
        if aggregation_strategy is None:
            aggregation_strategy = FedAvgGanAggregationStrategy()

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            aggregation_strategy=aggregation_strategy,
            client_selection_strategy=client_selection_strategy,
        )

    def server_payload(self, client_id: int) -> tuple:
        """Extract only the networks synchronized with the client."""
        network = getattr(Config().server, "network_to_sync", "both").lower()
        if network == "both":
            return super().server_payload(client_id)
        if network == "none":
            return None, None

        # GAN uses the same FedAvg extraction for each of its two networks.
        algorithm = cast(GAN, self.require_algorithm())
        if network == "generator":
            return FedAvg.extract_weights(algorithm, algorithm.generator), None
        if network == "discriminator":
            return None, FedAvg.extract_weights(algorithm, algorithm.discriminator)
        raise ValueError(f"Unknown value to attribute network_to_sync: {network}")
