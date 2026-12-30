"""
A federated learning server using Active Federated Learning, where in each round
clients are selected not uniformly at random, but with a probability conditioned
on the current model, as well as the data on the client, to maximize efficiency.

Reference:

Goetz et al., "Active Federated Learning", 2019.

https://arxiv.org/pdf/1909.12641.pdf
"""

import logging
import math

from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.defaults import DefaultReportingStrategy


class AFLReportingStrategy(DefaultReportingStrategy):
    """Reporting strategy that annotates AFL valuation metrics."""

    # The value comes from the loss before the training, so it is true at any epoch.
    answers_early = True

    def setup(self, context: ClientContext) -> None:
        """Flag the loss report before the client builds its trainer."""
        context.state["loss_report"] = "AFL"

    def build_report(self, context: ClientContext, report):
        report = super().build_report(context, report)

        total_loss = context.trainer.run_history.get_latest_metric("pre_train_loss")
        logging.info(
            "[Client #%d] Summed pre-training loss: %.6f", context.client_id, total_loss
        )
        num_samples = report.num_samples
        report.valuation = (
            total_loss / math.sqrt(num_samples) if num_samples > 0 else 0.0
        )
        return report
