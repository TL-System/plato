"""The server's part of hierarchical gradient blending, lines 1 to 11."""

import json
import logging
from types import SimpleNamespace

from hgb_blending import blend, vote
from hgb_model import LOSSES

from plato.config import Config
from plato.servers import fedavg
from plato.servers.strategies.aggregation import FedAvgAggregationStrategy


class HGBAggregationStrategy(FedAvgAggregationStrategy):
    """Average the models with the weights of Eq. 14."""

    async def aggregate_weights(
        self, updates, baseline_weights, weights_received, context
    ):
        if getattr(Config().algorithm, "blend_clients", True):
            weights = blend(
                {update.client_id: update.report.delta_g for update in updates},
                {update.client_id: update.report.delta_o for update in updates},
            )
            if weights is None:
                logging.info(
                    "[%s] No client generalized better, or a loss is not finite. "
                    "Using the numbers of samples.",
                    context.server,
                )
            else:
                logging.info(
                    "[%s] Weights of the clients: %s",
                    context.server,
                    {client_id: round(p, 3) for client_id, p in weights.items()},
                )
                # FedAvg divides by the sum of these numbers, which is 1.
                updates = [
                    SimpleNamespace(report=SimpleNamespace(num_samples=weight))
                    for weight in weights.values()
                ]
        return await super().aggregate_weights(
            updates, baseline_weights, weights_received, context
        )


class Server(fedavg.Server):
    """Send z to the clients and renew it from their answers."""

    def __init__(self, **parts):
        super().__init__(**parts)
        self.z = dict.fromkeys(LOSSES, 1 / len(LOSSES))

    async def _process_reports(self) -> None:
        # Sums depend a little on the order, and a delta O near 0 enlarges the
        # difference. The order of arrival would make every run a different one.
        self.updates.sort(key=lambda update: update.client_id)
        await super()._process_reports()

    def customize_server_response(self, server_response: dict, client_id) -> dict:
        server_response["z"] = self.z
        return super().customize_server_response(server_response, client_id)

    def weights_aggregated(self, updates) -> None:
        if getattr(Config().algorithm, "blend_modalities", True):
            self.z = vote((update.report.z for update in updates), LOSSES)
            logging.info(
                "[%s] Weights of the losses: %s",
                self,
                {name: round(weight, 3) for name, weight in self.z.items()},
            )

    def save_extra(self, round_number: int) -> None:
        """Save z, which the next round needs besides the model."""
        self.extra_path(round_number, "z.json").write_text(json.dumps(self.z))

    def load_extra(self, round_number: int) -> None:
        """Continue with z of the restored round."""
        self.z = json.loads(self.extra_path(round_number, "z.json").read_text())
