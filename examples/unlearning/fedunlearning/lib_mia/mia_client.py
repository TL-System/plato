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


class FedUnlearningReportingStrategy(DefaultReportingStrategy):
    """Reporting strategy that records sampler indices for unlearning."""

    def build_report(self, context: ClientContext, report):
        report = super().build_report(context, report)

        sampler = getattr(context, "sampler", None)

        if sampler is not None and hasattr(sampler, "subset_indices"):
            report.indices = sampler.subset_indices
            report.deleted_indices = []
            if hasattr(sampler, "deleted_subset_indices"):
                report.deleted_indices = sampler.deleted_subset_indices
        else:
            report.indices = []
            report.deleted_indices = []

        return report
