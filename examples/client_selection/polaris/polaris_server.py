"""
Polaris: asynchronous client selection via geometric programming.

Reference:

Y. Kang and B. Li, "Polaris: Accelerating Asynchronous Federated Learning with
Client Selection," IEEE Transactions on Cloud Computing, 12(2), 446-458, 2024.

https://iqua.ece.toronto.edu/papers/ykang-tcc24.pdf
"""

import json

from polaris_aggregation_strategy import PolarisAggregationStrategy
from polaris_selection_strategy import PolarisSelectionStrategy

from plato.config import Config
from plato.servers import fedavg


class Server(fedavg.Server):
    """Polaris server configured with aggregation and selection strategies."""

    aggregation_strategy: PolarisAggregationStrategy

    def __init__(
        self, model=None, datasource=None, algorithm=None, trainer=None, callbacks=None
    ):
        server_cfg = Config().server

        aggregation_strategy = PolarisAggregationStrategy(
            alpha=getattr(server_cfg, "polaris_alpha", 10.0),
        )

        selection_strategy = PolarisSelectionStrategy(
            beta=getattr(server_cfg, "polaris_beta", 1.0),
            staleness_weight=getattr(server_cfg, "polaris_staleness_weight", 1.0),
        )

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            aggregation_strategy=aggregation_strategy,
            client_selection_strategy=selection_strategy,
        )

    def save_extra(self, round_number: int) -> None:
        """Save what the server has learned about the clients."""
        state = {
            name: values.tolist()
            for name, values in self.context.state["polaris"].items()
        }
        state["unexplored"] = sorted(self.aggregation_strategy.unexplored_clients or ())
        path = self.extra_path(round_number, "polaris.json")
        path.write_text(json.dumps(state))

    def load_extra(self, round_number: int) -> None:
        """Go on with that knowledge."""
        state = json.loads(self.extra_path(round_number, "polaris.json").read_text())
        self.aggregation_strategy.unexplored_clients = set(state.pop("unexplored"))
        for name, values in state.items():
            self.context.state["polaris"][name][:] = values
