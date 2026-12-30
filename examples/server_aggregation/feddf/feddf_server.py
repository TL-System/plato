"""Server wrapper for the FedDF server aggregation example."""

from __future__ import annotations

from feddf_algorithm import Algorithm as FedDFAlgorithm
from feddf_server_strategy import FedDFAggregationStrategy
from feddf_utils import stack_proxy_inputs

from plato.servers import fedavg


class Server(fedavg.Server):
    """A federated learning server using FedDF distillation aggregation."""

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
            aggregation_strategy = FedDFAggregationStrategy()

        selected_algorithm = algorithm or FedDFAlgorithm

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=selected_algorithm,
            trainer=trainer,
            callbacks=callbacks,
            aggregation_strategy=aggregation_strategy,
            client_selection_strategy=client_selection_strategy,
        )

    def server_payload(self, client_id: int) -> dict:
        """Send weights together with the shared proxy inputs for FedDF."""
        strategy = self.aggregation_strategy
        if not isinstance(strategy, FedDFAggregationStrategy):
            raise TypeError("FedDF requires a FedDFAggregationStrategy.")
        proxy_dataset = strategy._resolve_proxy_dataset(self.context)
        proxy_inputs = self.context.state.get("feddf_proxy_inputs")
        if proxy_inputs is None:
            proxy_inputs = stack_proxy_inputs(proxy_dataset)
        self.context.state["feddf_proxy_inputs"] = proxy_inputs

        return {
            "weights": super().server_payload(client_id),
            "proxy_inputs": proxy_inputs,
        }

    def get_logged_items(self) -> dict:
        """Report server distillation separately from client visits."""
        logged = super().get_logged_items()
        logged["feddf_server_distillation_time"] = self.context.state.get(
            "feddf_server_distillation_time", 0.0
        )
        return logged
