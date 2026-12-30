"""
A federated learning server using Port.

Reference:

"How Asynchronous can Federated Learning Be?"

"""

from plato.servers import fedavg
from plato.servers.strategies import PortAggregationStrategy


class Server(fedavg.Server):
    """A federated learning server using the Port aggregation strategy."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
    ):
        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            aggregation_strategy=PortAggregationStrategy(),
        )

    async def _finish_round(self) -> None:
        try:
            await super()._finish_round()
        except FileNotFoundError as error:
            # Report the missing checkpoint once, outside the socket handler.
            self._stop(error)
