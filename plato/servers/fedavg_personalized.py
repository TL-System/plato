"""
A personalized federated learning server that starts from a number of regular
rounds of federated learning. In these regular rounds, only a subset of the
total clients can be selected to perform the local update (the ratio of which is
a configuration setting). After all regular rounds are completed, it starts one
final round of personalization, where every client performs local training using
its local dataset.
"""

import logging

from plato.clients.transport import TransportLimits
from plato.config import Config
from plato.servers import fedavg
from plato.servers.strategies.aggregation import FedAvgAggregationStrategy
from plato.servers.strategies.client_selection import (
    PersonalizedRatioSelectionStrategy,
)
from plato.trainers.base import check_private_training
from plato.trainers.strategies.testing import format_score


class KeepGlobalModelStrategy(FedAvgAggregationStrategy):
    """Leave the global model as it is, whatever the clients send."""

    async def aggregate_weights(
        self, updates, baseline_weights, weights_received, context
    ):
        """Return the current global model."""
        return baseline_weights


class Server(fedavg.Server):
    """
    A personalized FL server that controls how many clients will participate in
    the training process, and that adds a final personalization round with all
    clients sampled. That round personalizes and measures the clients. It does not
    change the global model.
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
        self._waiting_for_busy_clients = False

    def init_trainer(self) -> None:
        """Reject a private run before starting any clients."""
        super().init_trainer()
        check_private_training(self.trainer, personalization=True)

    def customize_server_response(self, server_response: dict, client_id: int) -> dict:
        """A client can supply a private trainer unknown to the server."""
        server_response["personalization_round"] = self._last_round()
        return server_response

    @property
    def _personalizing(self) -> bool:
        return self.current_round > self.personalization_rounds

    @property
    def _batched(self) -> bool:
        """Reuse local workers in the personalization round, whatever their number."""
        return super()._batched or (self._personalizing and not self._fixed_ids)

    async def _select_clients(self, for_next_batch: bool = False) -> None:
        """Select every client once the regular rounds are over and nobody is busy."""
        if self._waiting_for_busy_clients or (
            not for_next_batch and self.current_round >= self.personalization_rounds
        ):
            # Only an asynchronous run on the real clock leaves clients behind.
            self._waiting_for_busy_clients = bool(self.training_clients)
            if self._waiting_for_busy_clients:
                logging.info(
                    "[%s] Waiting for %d busy client(s) before the personalization "
                    "round.",
                    self,
                    len(self.training_clients),
                )
                # Otherwise the periodic task would aggregate the last round again.
                self.updates = self.context.updates = []
                return
            self._include_every_client()
            for_next_batch = False
        await super()._select_clients(for_next_batch)

    async def _process_clients(self, client_info: tuple[float, int, dict]) -> None:
        """Drop a regular update that arrives after the last regular round."""
        if not self._waiting_for_busy_clients:
            await super()._process_clients(client_info)
            return
        logging.info(
            "[%s] Dropping the late regular update from client #%d.",
            self,
            client_info[1],
        )
        self._release_processed_payloads()
        await self._select_clients()

    async def _client_disconnected(self, sid: str) -> None:
        """Stop waiting for a client whose worker or device is gone."""
        await super()._client_disconnected(sid)
        if self._waiting_for_busy_clients:
            await self._select_clients()

    async def _evaluate_model(self) -> None:
        """Report the clients' accuracy in the personalization round."""
        await super()._evaluate_model()
        if self._personalizing and self._tests_model():
            # The server tested its own model, which is not personalized.
            self.accuracy, self.accuracy_std = self._client_accuracy()
            logging.info(
                "[%s] The server tested what is still the global model of round %d. "
                "Average personalized client %s.",
                self,
                self.personalization_rounds,
                format_score(self.trainer, self.accuracy),
            )

    def _include_every_client(self) -> None:
        """Let the next round wait for, and hold, an update from every client."""
        # The updates of that round are personalized, so they are not averaged.
        self.aggregation_strategy = KeepGlobalModelStrategy()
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

    def _reached_target(self, accuracy: float) -> str | None:
        """Ignore the target in regular rounds, which precede personalization."""
        if not self._personalizing:
            return None
        return super()._reached_target(accuracy)
