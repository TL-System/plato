"""Client implementation for the FedDF server aggregation example."""

from __future__ import annotations

import time

from feddf_utils import (
    collect_proxy_logits,
    resolve_algorithm_value,
)
from torch.utils.data import TensorDataset

from plato.clients.strategies.defaults import DefaultTrainingStrategy


class FedDFTrainingStrategy(DefaultTrainingStrategy):
    """Train locally, then send teacher logits on a shared proxy set."""

    def __init__(
        self,
        *,
        proxy_batch_size: int | None = None,
    ) -> None:
        super().__init__()
        self.proxy_batch_size = proxy_batch_size

    def load_payload(self, context, server_payload) -> None:
        """Load model weights and cache the shared proxy inputs from the server."""
        if not isinstance(server_payload, dict):
            raise TypeError("FedDF expects a dictionary payload from the server.")

        if "weights" not in server_payload or "proxy_inputs" not in server_payload:
            raise KeyError(
                "FedDF server payload must include 'weights' and 'proxy_inputs'."
            )

        context.state["feddf_proxy_inputs"] = server_payload["proxy_inputs"]
        super().load_payload(context, server_payload["weights"])

    def payload(self, context, model, report):
        """Send the logits of the model on the proxy set instead of its weights."""
        proxy_inputs = context.state["feddf_proxy_inputs"]
        tic = time.perf_counter()
        logits = collect_proxy_logits(
            model,
            TensorDataset(proxy_inputs),
            batch_size=resolve_algorithm_value(
                "proxy_batch_size", self.proxy_batch_size, 128
            ),
            device=context.trainer.device,
        )
        report.feddf_proxy_logits_time = time.perf_counter() - tic
        context.processing_time += report.feddf_proxy_logits_time
        report.payload_type = "feddf_logits"
        report.proxy_size = len(proxy_inputs)

        return {"logits": logits}
