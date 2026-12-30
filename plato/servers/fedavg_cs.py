"""Federated averaging at the center and within each silo."""

import asyncio
import logging
import random

from plato.config import Config
from plato.servers import fedavg, workers
from plato.trainers.strategies.testing import format_score


class Server(fedavg.Server):
    """Cross-silo federated learning server using federated averaging."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        aggregation_strategy=None,
    ):
        workers.check_edge_requests()
        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            aggregation_strategy=aggregation_strategy,
        )

        self.current_global_round = 0
        self.average_accuracy = float("nan")
        self.std_accuracy = float("nan")

        if self.edge_id:
            self._round_requested = False
            self.model_aggregated = asyncio.Event()
            self.clients_pool = list(workers.silo(self.total_clients, self.edge_id))
            self.total_clients = len(self.clients_pool)
            self.clients_per_round = len(
                workers.silo(self.clients_per_round, self.edge_id)
            )
            self.edge_training_time = 0
            self.edge_comm_time = 0
        elif self.is_central:
            self.clients_per_round = len(workers.edge_ids())
            self.total_clients = self.clients_per_round

    def configure(self) -> None:
        """Check every silo before starting any of them."""
        config = Config()
        if (
            getattr(config.algorithm, "cross_silo", False)
            and config.clients.per_round < config.algorithm.total_silos
        ):
            raise ValueError(
                f"clients.per_round ({config.clients.per_round}) must be at least "
                f"algorithm.total_silos ({config.algorithm.total_silos})."
            )

        super().configure()

    async def run_global_round(self) -> None:
        """Start when both the global model and the local workers are ready."""
        self._round_requested = True
        if self.training_started:
            await self._run_round_action(self._select_clients)
        await self.model_aggregated.wait()
        self.model_aggregated.clear()

    async def _select_clients(self, for_next_batch=False):
        if self.edge_id and self.current_round == 0:
            # Never wait for the center while holding the local round lock.
            if not self._round_requested:
                return
            self._round_requested = False
            if (seed := getattr(Config().server, "random_seed", None)) is not None:
                # A seed per silo and global round needs no state on resume.
                key = f"{seed}, {self.edge_id}, {self.current_global_round}"
                self.context.rng.seed(key)
                random.seed(f"server {key}")
        await super()._select_clients(for_next_batch=for_next_batch)

    def customize_server_response(self, server_response: dict, client_id) -> dict:
        """Wrap up generating the server response with any additional information."""
        server_response["current_global_round"] = (
            self.current_round if self.is_central else self.current_global_round
        )
        return server_response

    async def _aggregate_reports(self) -> None:
        """Use server identity for aggregation even when running at an edge."""
        trainer = self.require_trainer()
        client_id = trainer.client_id
        trainer.set_client_id(0)
        try:
            await super()._aggregate_reports()
        finally:
            trainer.set_client_id(client_id)

    async def _evaluate_model(self) -> None:
        """Evaluate the central or edge model at the configured tier."""
        if getattr(Config().clients, "do_test", False) or (
            self.is_central and self.edge_do_test
        ):
            if self.edge_id:
                self.average_accuracy, self.std_accuracy = self._client_accuracy()
            else:
                field = "accuracy" if self.edge_do_test else "average_accuracy"
                self.average_accuracy, self.std_accuracy = self.get_accuracy_mean_std(
                    self.updates, accuracy_field=field
                )

            logging.info(
                "[%s] Average client %s.",
                self,
                format_score(self.trainer, self.average_accuracy),
            )

        if self.do_test:
            await self._test_global_model()
        else:
            self.accuracy = self.average_accuracy
            self.accuracy_std = self.std_accuracy

    def get_logged_items(self) -> dict:
        """Get items to be logged by the LogProgressCallback class in a .csv file."""
        logged_items = super().get_logged_items()

        logged_items["global_round"] = self.current_global_round
        logged_items["average_accuracy"] = self.average_accuracy
        logged_items["edge_agg_num"] = Config().algorithm.local_rounds
        logged_items["local_epoch_num"] = Config().trainer.epochs

        if self.is_central:
            logged_items["comm_time"] = max(
                (
                    update.report.comm_time + update.report.edge_server_comm_time
                    for update in self.updates
                ),
                default=0,
            )

        return logged_items

    async def wrap_up(self) -> None:
        """Finish the local round after its callbacks have written the results."""
        if not self.edge_id:
            await super().wrap_up()
            return

        logged = self.get_logged_items()
        self.edge_training_time += logged["round_time"]
        self.edge_comm_time += logged["comm_time"]
        if self.current_round == Config().algorithm.local_rounds:
            self.current_round = self.context.current_round = 0
            self.current_global_round += 1
            self.model_aggregated.set()
