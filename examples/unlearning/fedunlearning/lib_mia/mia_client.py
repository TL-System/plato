"""
References:

Liu et al., "FedEraser: Enabling Efficient Client-Level Data Removal from Federated Learning Models,"
in IWQoS 2021.

Shokri et al., "Membership Inference Attacks Against Machine Learning Models," in IEEE S&P 2017.

https://ieeexplore.ieee.org/document/9521274
https://arxiv.org/pdf/1610.05820.pdf
"""

from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.defaults import DefaultReportingStrategy
from plato.config import Config


class FedUnlearningReportingStrategy(DefaultReportingStrategy):
    """Report the sample numbers that the membership inference attack needs."""

    def build_report(self, context: ClientContext, report):
        report = super().build_report(context, report)
        if getattr(Config().server, "mia_eval", False):
            sampler = context.sampler
            report.indices = getattr(sampler, "subset_indices", [])
            report.deleted_indices = getattr(sampler, "deleted_subset_indices", [])
        return report
