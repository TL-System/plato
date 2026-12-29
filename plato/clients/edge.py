"""
A federated learning client at the edge server in a cross-silo training workload.
"""

from plato.clients import simple
from plato.clients.strategies import (
    EdgeLifecycleStrategy,
    EdgeTrainingStrategy,
    LifecycleStrategy,
)


class Client(simple.Client):
    """A federated learning client at the edge server in a cross-silo training workload."""

    def __init__(
        self,
        server,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        *,
        lifecycle_strategy: LifecycleStrategy | None = None,
    ) -> None:
        self.server = server
        if lifecycle_strategy is None:
            lifecycle_strategy = EdgeLifecycleStrategy()
        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            lifecycle_strategy=lifecycle_strategy,
            training_strategy=EdgeTrainingStrategy(),
        )
