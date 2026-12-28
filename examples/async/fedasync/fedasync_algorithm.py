from collections import OrderedDict

from plato.algorithms import fedavg


class Algorithm(fedavg.Algorithm):
    """The federated learning algorithm for FedAsync, used by the server."""

    async def aggregate_weights(
        self, baseline_weights, weights_received, mixing=0.9, **kwargs
    ):
        """Mix received weights and keep the baseline for omitted keys."""
        updated_weights = OrderedDict(baseline_weights)
        for name, weight in weights_received[0].items():
            updated_weights[name] = (
                baseline_weights[name] * (1 - mixing) + weight * mixing
            )

        return updated_weights
