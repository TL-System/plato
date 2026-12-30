"""
A federated learning server using Hermes.
"""

from typing import Any, Sequence

import hermes_pruning as pruning

from plato.servers import fedavg_personalized as personalized_server
from plato.servers.strategies.aggregation import HermesAggregationStrategy


class Server(personalized_server.Server):
    """A federated learning server using the Hermes algorithm."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        aggregation_strategy=None,
    ):
        if aggregation_strategy is None:
            aggregation_strategy = HermesAggregationStrategy()

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            aggregation_strategy=aggregation_strategy,
        )
        self.masks_received: list[list] = []
        self.aggregated_clients_model: dict[int, dict] = {}
        self.total_samples = 0

    def update_client_model(
        self,
        aggregated_clients_models: Sequence[Any],
        updates: Sequence[Any],
    ) -> None:
        """Update clients' models."""
        for client_model, update in zip(
            aggregated_clients_models, updates, strict=True
        ):
            self.aggregated_clients_model[update.client_id] = client_model

    def server_payload(self, client_id: int) -> Any:
        """Send the client's personalized model after its first participation."""
        if client_id in self.aggregated_clients_model:
            return self.aggregated_clients_model[client_id]
        return super().server_payload(client_id)

    def weights_received(
        self, weights_received: Sequence[tuple[dict, list | None]]
    ) -> list[dict]:
        """Separate masks from weights, including clients yet to prune."""
        model = self.require_trainer().model
        if model is None:
            raise RuntimeError("Hermes requires an initialized model.")
        self.masks_received = [
            mask if mask is not None else pruning.make_init_mask(model)
            for _, mask in weights_received
        ]
        return [weights for weights, _ in weights_received]
