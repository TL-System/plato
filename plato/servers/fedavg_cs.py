"""
A cross-silo federated learning server using federated averaging, as either edge or central servers.
"""

import asyncio
import logging
import os
import random

import numpy as np

from plato.config import Config
from plato.datasources import registry as datasources_registry
from plato.processors import registry as processor_registry
from plato.samplers import all_inclusive
from plato.samplers import registry as samplers_registry
from plato.servers import fedavg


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

        if Config().is_edge_server():
            # An edge client waits for the event that a certain number of
            # aggregations are completed
            self.model_aggregated = asyncio.Event()

            # An edge client waits for the event that a new global round begins
            # before starting the first round of local aggregation
            self.new_global_round_begins = asyncio.Event()

            edge_server_id = Config().args.id - Config().clients.total_clients

            # Compute the total number of clients in each silo for edge servers
            edges_total_clients = [
                len(i)
                for i in np.array_split(
                    np.arange(Config().clients.total_clients),
                    Config().algorithm.total_silos,
                )
            ]
            self.total_clients = edges_total_clients[edge_server_id - 1]

            self.clients_per_round = [
                len(i)
                for i in np.array_split(
                    np.arange(Config().clients.per_round),
                    Config().algorithm.total_silos,
                )
            ][edge_server_id - 1]

            starting_client_id = sum(edges_total_clients[: edge_server_id - 1])
            self.clients_pool = list(
                range(
                    starting_client_id + 1, starting_client_id + 1 + self.total_clients
                )
            )

            logging.info(
                "[Edge server #%d (#%d)] Started training on %d clients with %d per round.",
                Config().args.id,
                os.getpid(),
                self.total_clients,
                self.clients_per_round,
            )

            # The training time of a edge server in one global round
            self.edge_training_time = 0

            # The training time of a edge server with its clients in one global round
            self.edge_comm_time = 0

        # Compute the number of clients for the central server
        if Config().is_central_server():
            self.clients_per_round = Config().algorithm.total_silos
            self.total_clients = self.clients_per_round

            logging.info(
                "The central server starts training with %s edge servers.",
                self.total_clients,
            )

    def configure(self) -> None:
        """
        Booting the federated learning server by setting up the data, model, and
        creating the clients.
        """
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

        if Config().is_edge_server():
            logging.info(
                "Configuring edge server #%d as a %s server.",
                Config().args.id,
                Config().algorithm.type,
            )
            logging.info(
                "[Edge server #%d (#%d)] Training with %s local aggregation rounds.",
                Config().args.id,
                os.getpid(),
                Config().algorithm.local_rounds,
            )

            self.init_trainer()
            trainer = self.require_trainer()
            trainer.set_client_id(Config().args.id)

            # Prepares this server for processors that processes outbound and inbound
            # data payloads
            self.outbound_processor, self.inbound_processor = processor_registry.get(
                "Server", server_id=os.getpid(), trainer=trainer
            )

            if (
                hasattr(Config().server, "edge_do_test")
                and Config().server.edge_do_test
            ):
                self.datasource = datasources_registry.get(client_id=0)
                datasource = self.datasource
                self.testset = datasource.get_test_set()

                if hasattr(Config().data, "testset_sampler"):
                    # Set the sampler for test set
                    self.testset_sampler = samplers_registry.get(
                        datasource, Config().args.id, testing=True
                    )
                else:
                    if hasattr(Config().data, "testset_size"):
                        self.testset_sampler = all_inclusive.Sampler(
                            datasource, testing=True
                        )

    async def _select_clients(self, for_next_batch=False):
        if Config().is_edge_server() and not for_next_batch:
            if self.current_round == 0:
                # Wait until this edge server is selected by the central server
                # to avoid the edge server selects clients and clients begin training
                # before the edge server is selected
                await self.new_global_round_begins.wait()
                self.new_global_round_begins.clear()

                if hasattr(Config().server, "random_seed"):
                    # Edge servers do not call run(). A seed per silo and global
                    # round needs no saved state when a run resumes.
                    seed = Config().server.random_seed
                    key = f"{seed}, {Config().args.id}, {self.current_global_round}"
                    self.context.rng.seed(key)
                    random.seed(f"server {key}")

        await super()._select_clients(for_next_batch=for_next_batch)

    def customize_server_response(self, server_response: dict, client_id) -> dict:
        """Wrap up generating the server response with any additional information."""
        server_response["current_global_round"] = (
            self.current_round
            if Config().is_central_server()
            else self.current_global_round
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
        edge_test = getattr(Config().server, "edge_do_test", False)
        if getattr(Config().clients, "do_test", False) or (
            Config().is_central_server() and edge_test
        ):
            if Config().is_edge_server():
                self.average_accuracy, self.std_accuracy = self._client_accuracy()
            else:
                self.average_accuracy, self.std_accuracy = self.get_accuracy_mean_std(
                    self.updates,
                    accuracy_field="accuracy" if edge_test else "average_accuracy",
                )

            logging.info(
                "[%s] Average client accuracy: %.2f%%.",
                self,
                100 * self.average_accuracy,
            )

        if (
            Config().is_central_server() and getattr(Config().server, "do_test", False)
        ) or (Config().is_edge_server() and edge_test):
            await self._test_global_model()
        else:
            self.accuracy = self.average_accuracy
            self.accuracy_std = self.std_accuracy

    def clients_processed(self):
        """Additional work to be performed after client reports have been processed."""
        # Record results into a .csv file
        if Config().is_central_server():
            super().clients_processed()

        if Config().is_edge_server():
            logged_items = self.get_logged_items()
            self.edge_training_time += logged_items["round_time"]
            self.edge_comm_time += logged_items["comm_time"]

            # When a certain number of aggregations are completed, an edge client
            # needs to be signaled to send a report to the central server
            if self.current_round == Config().algorithm.local_rounds:
                logging.info(
                    "[Server #%d] Completed %s rounds of local aggregation.",
                    os.getpid(),
                    Config().algorithm.local_rounds,
                )
                self.model_aggregated.set()

                self.current_round = 0
                self.current_global_round += 1

    def get_logged_items(self) -> dict:
        """Get items to be logged by the LogProgressCallback class in a .csv file."""
        logged_items = fedavg.Server.get_logged_items(self)

        logged_items["global_round"] = self.current_global_round
        logged_items["average_accuracy"] = self.average_accuracy
        logged_items["edge_agg_num"] = Config().algorithm.local_rounds
        logged_items["local_epoch_num"] = Config().trainer.epochs

        if Config().is_central_server():
            logged_items["comm_time"] = max(
                (
                    update.report.comm_time + update.report.edge_server_comm_time
                    for update in self.updates
                ),
                default=0,
            )

        return logged_items

    async def wrap_up(self) -> None:
        """Wrapping up when each round of training is done."""
        if Config().is_central_server():
            await super().wrap_up()
