"""
A personalized federated learning server that starts from a number of regular
rounds of federated learning. In these regular rounds, only a subset of the
total clients can be selected to perform the local update (the ratio of which is
a configuration setting). After all regular rounds are completed, it starts one
final round of personalization, where every client performs local training using
its local dataset.
"""

from plato.clients.transport import TransportLimits
from plato.config import Config
from plato.servers import fedavg
from plato.servers.strategies.client_selection import (
    PersonalizedRatioSelectionStrategy,
)


class Server(fedavg.Server):
    """
    A personalized FL server that controls how many clients will participate in
    the training process, and that adds a final personalization round with all
    clients sampled.
    """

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
        ratio = 1.0
        if hasattr(Config().algorithm, "personalization"):
            personalization_cfg = Config().algorithm.personalization
            if hasattr(personalization_cfg, "participating_client_ratio"):
                ratio = personalization_cfg.participating_client_ratio

        personalization_rounds = Config().trainer.rounds

        if client_selection_strategy is None:
            client_selection_strategy = PersonalizedRatioSelectionStrategy(
                ratio=ratio,
                personalization_rounds=personalization_rounds,
            )

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            aggregation_strategy=aggregation_strategy,
            client_selection_strategy=client_selection_strategy,
        )
        self.personalization_rounds = personalization_rounds

    @property
    def _batched(self) -> bool:
        """Reuse local workers in the personalization round, whatever their number."""
        return super()._batched or (
            self.current_round > self.personalization_rounds and not self._fixed_ids
        )

    async def _select_clients(self, for_next_batch: bool = False) -> None:
        """Select every client for the round that follows the regular ones."""
        if not for_next_batch and self.current_round >= self.personalization_rounds:
            self._include_every_client()
        await super()._select_clients(for_next_batch)

    def _include_every_client(self) -> None:
        """Let the next round wait for, and hold, an update from every client."""
        sharing = self.clients_per_round
        if self.asynchronous_mode:
            # Late updates come from regular rounds, so they are not personalized.
            sharing = self.minimum_clients
            self.asynchronous_mode = False
            self.reported_clients = []
            self._release_processed_payloads()
        self.uplink_bandwidth *= sharing / self.total_clients
        self.clients_per_round = self.context.clients_per_round = self.total_clients
        self.transport_limits = TransportLimits.from_config(self.total_clients)

    def _last_round(self) -> int:
        """Return the personalization round, which follows the regular rounds."""
        return self.personalization_rounds + 1

    async def wrap_up(self) -> None:
        """Wraps up when each round of training is done."""
        if self.current_round > self.personalization_rounds:
            await super().wrap_up()
        else:
            self.save_to_checkpoint()
