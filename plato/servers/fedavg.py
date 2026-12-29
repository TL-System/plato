"""
A simple federated learning server using federated averaging.
"""

import asyncio
import logging
import math
import os

from plato.algorithms import registry as algorithms_registry
from plato.config import Config
from plato.datasources import registry as datasources_registry
from plato.evaluators.runner import check_configured_evaluation
from plato.processors import registry as processor_registry
from plato.samplers import all_inclusive
from plato.servers import base, evaluation_logging
from plato.servers.strategies.aggregation import FedAvgAggregationStrategy
from plato.servers.strategies.aggregation.fedavg import validate_aggregation_inputs
from plato.trainers import registry as trainers_registry
from plato.utils import csv_processor, fonts


class Server(base.Server):
    """Federated learning server using federated averaging."""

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
        for hook in ("aggregate_weights", "aggregate_deltas"):
            if callable(getattr(type(self), hook, None)):
                raise TypeError(
                    f"{type(self).__name__}.{hook} is no longer a server hook. "
                    f"Implement {hook} on a FedAvgAggregationStrategy subclass "
                    "and pass it as aggregation_strategy=... instead."
                )

        super().__init__(
            callbacks=callbacks, client_selection_strategy=client_selection_strategy
        )

        self.custom_model = model
        self.model = None

        self.custom_algorithm = algorithm
        self.algorithm = None

        self.custom_trainer = trainer
        self.trainer = None

        self.custom_datasource = datasource
        self.datasource = None

        self.testset = None
        self.testset_sampler = None
        self.total_samples = 0

        self.total_clients = Config().clients.total_clients
        self.clients_per_round = Config().clients.per_round

        # Initialize aggregation strategy (default: FedAvg)
        self.aggregation_strategy = aggregation_strategy or FedAvgAggregationStrategy()

        logging.info(
            "[Server #%d] Started training on %d clients with %d per round.",
            os.getpid(),
            self.total_clients,
            self.clients_per_round,
        )

    def configure(self) -> None:
        """
        Booting the federated learning server by setting up the data, model, and
        creating the clients.
        """
        super().configure()

        total_rounds = Config().trainer.rounds
        target_accuracy = None
        target_perplexity = None

        if hasattr(Config().trainer, "target_accuracy"):
            target_accuracy = Config().trainer.target_accuracy
        elif hasattr(Config().trainer, "target_perplexity"):
            target_perplexity = Config().trainer.target_perplexity

        if target_accuracy:
            logging.info(
                "Training: %s rounds or accuracy above %.1f%%\n",
                total_rounds,
                100 * target_accuracy,
            )
        elif target_perplexity:
            logging.info(
                "Training: %s rounds or perplexity below %.1f\n",
                total_rounds,
                target_perplexity,
            )
        else:
            logging.info("Training: %s rounds\n", total_rounds)

        self.init_trainer()

        # Prepares this server for processors that processes outbound and inbound
        # data payloads
        self.outbound_processor, self.inbound_processor = processor_registry.get(
            "Server", server_id=os.getpid(), trainer=self.trainer
        )

        # Setup context for aggregation strategy
        self.context.trainer = self.trainer
        self.context.algorithm = self.algorithm

        # Setup aggregation strategy
        self.aggregation_strategy.setup(self.context)

        if not (hasattr(Config().server, "do_test") and not Config().server.do_test):
            check_configured_evaluation(
                getattr(self.trainer, "model", None),
                getattr(self.trainer, "tokenizer", None),
            )
            if self.datasource is None and self.custom_datasource is None:
                self.datasource = datasources_registry.get(client_id=0)
            elif self.datasource is None and self.custom_datasource is not None:
                self.datasource = self.custom_datasource()

            datasource = self.require_datasource()
            self.testset = datasource.get_test_set()
            if hasattr(Config().data, "testset_size"):
                self.testset_sampler = all_inclusive.Sampler(datasource, testing=True)

        # Initialize the test accuracy csv file if clients compute locally
        if (
            hasattr(Config().clients, "do_test")
            and Config().clients.do_test
            and (
                hasattr(Config(), "results")
                and hasattr(Config().results, "record_clients_accuracy")
                and Config().results.record_clients_accuracy
            )
        ):
            accuracy_csv_file = (
                f"{Config().params['result_path']}/{os.getpid()}_accuracy.csv"
            )
            accuracy_headers = ["round", "client_id", "accuracy"]
            csv_processor.initialize_csv(
                accuracy_csv_file, accuracy_headers, Config().params["result_path"]
            )

    def init_trainer(self) -> None:
        """Setting up the global model, trainer, and algorithm."""
        if self.model is None and self.custom_model is not None:
            self.model = self.custom_model

        if self.trainer is None and self.custom_trainer is None:
            self.trainer = trainers_registry.get(model=self.model)
        elif self.trainer is None and self.custom_trainer is not None:
            self.trainer = self.custom_trainer(model=self.model)

        if self.algorithm is None and self.custom_algorithm is None:
            self.algorithm = algorithms_registry.get(trainer=self.trainer)
        elif self.algorithm is None and self.custom_algorithm is not None:
            self.algorithm = self.custom_algorithm(trainer=self.trainer)

    def _validate_aggregation_inputs(
        self, updates: list, payloads: list, baseline_weights=None
    ) -> None:
        """Validate ingress before dispatch; backends may extend tree validation."""
        validate_aggregation_inputs(updates, payloads)
        algorithm = self.algorithm
        validator = getattr(algorithm, "validate_weights", None)
        if algorithm is not None and callable(validator):
            baseline = (
                algorithm.extract_weights()
                if baseline_weights is None else baseline_weights
            )
            for update, payload in zip(updates, payloads, strict=True):
                if getattr(update.report, "type", "weights") != "features":
                    validator(payload, baseline, client_id=update.client_id)

    def _validate_original_positions(
        self, original: tuple, current: list, description: str
    ) -> None:
        """Reject observable reassociation within the positional hook contract."""
        positions = {}
        for index, item in enumerate(original):
            positions.setdefault(id(item), set()).add(index)
        for index, item in enumerate(current):
            original_positions = positions.get(id(item))
            if original_positions is not None and index not in original_positions:
                raise ValueError(
                    f"client {self.updates[index].client_id}: {description} "
                    "reordered the original client association."
                )

    async def _process_reports(self) -> None:
        """Aggregate a round, evaluate it and notify callbacks."""
        await self._aggregate_reports()
        await self._evaluate_model()
        self.clients_processed()
        self.callback_handler.call_event("on_clients_processed", self)

    async def _aggregate_reports(self) -> None:
        """Validate client reports and dispatch to the configured strategy."""
        weights_received = [update.payload for update in self.updates]
        validator = getattr(self.algorithm, "validate_weights", None)
        baseline_weights = (
            self.require_algorithm().extract_weights() if callable(validator) else None
        )
        self._validate_aggregation_inputs(
            self.updates, weights_received, baseline_weights
        )
        received_order = tuple(weights_received)
        if baseline_weights is not None:
            received_updates = tuple(self.updates)
            received_reports = tuple(update.report for update in self.updates)
            received_clients = tuple(update.client_id for update in self.updates)

        weights_received = self.weights_received(weights_received)
        self.callback_handler.call_event("on_weights_received", self, weights_received)
        self._validate_aggregation_inputs(
            self.updates, weights_received, baseline_weights
        )
        if baseline_weights is not None:
            self._validate_original_positions(
                received_order, weights_received, "transformed weights"
            )

        # Notify client selection strategy about received reports
        self.context.server = self
        self.context.updates = self.updates
        self.context.current_round = self.current_round
        self.client_selection_strategy.on_reports_received(self.updates, self.context)

        if baseline_weights is not None:
            # The selector is the last mutable hook before aggregation dispatch.
            self._validate_aggregation_inputs(
                self.updates, weights_received, baseline_weights
            )
            self._validate_original_positions(
                received_order, weights_received, "transformed weights"
            )
            self._validate_original_positions(
                received_updates, self.updates, "received reports"
            )
            self._validate_original_positions(
                received_reports,
                [update.report for update in self.updates],
                "received reports",
            )
            for update, client_id in zip(self.updates, received_clients, strict=True):
                if update.client_id != client_id:
                    raise ValueError(
                        f"client {update.client_id}: report association changed "
                        f"from original client {client_id}."
                    )

        algorithm = self.require_algorithm()
        if baseline_weights is None:
            baseline_weights = algorithm.extract_weights()

        strategy = self.aggregation_strategy
        updated_weights = await strategy.aggregate_weights(
            self.updates, baseline_weights, weights_received, self.context
        )
        if updated_weights is None:
            deltas_received = algorithm.compute_weight_deltas(
                baseline_weights, weights_received
            )
            self._validate_aggregation_inputs(
                self.updates, deltas_received, baseline_weights
            )
            deltas = await strategy.aggregate_deltas(
                self.updates, deltas_received, self.context
            )
            updated_weights = algorithm.update_weights(deltas)

        algorithm.load_weights(updated_weights)
        self.total_samples = sum(update.report.num_samples for update in self.updates)
        self.weights_aggregated(self.updates)
        self.callback_handler.call_event("on_weights_aggregated", self, self.updates)

    async def _evaluate_model(self) -> None:
        """Use client reports when server-side testing is disabled."""
        if not getattr(Config().server, "do_test", True):
            self.accuracy, self.accuracy_std = self._client_accuracy()
            logging.info(
                "[%s] Average client accuracy: %.2f%%.", self, 100 * self.accuracy
            )
            return
        await self._test_global_model()

    def _client_accuracy(self) -> tuple[float, float]:
        """Exclude the placeholder zero sent by clients that skipped testing."""
        clients = Config().clients
        updates = self.updates
        if not getattr(clients, "do_test", False):
            updates = []
        elif interval := getattr(clients, "test_interval", None):
            # The same rule as in the client's training strategy.
            cross_silo = getattr(Config().algorithm, "cross_silo", False)
            updates = [
                update
                for update in updates
                if (trained := self.current_round - update.staleness) % interval == 0
                or (trained > Config().trainer.rounds and not cross_silo)
            ]
        return self.get_accuracy_mean_std(updates)

    async def _test_global_model(self) -> None:
        """Test the updated model on the server's test set."""
        logging.info("[%s] Started model testing.", self)
        self.accuracy = await asyncio.to_thread(
            self.require_trainer().test, self.testset, self.testset_sampler
        )

        if hasattr(Config().trainer, "target_perplexity"):
            logging.info(
                fonts.colourize(
                    f"[{self}] Global model perplexity: {self.accuracy:.2f}\n"
                )
            )
        else:
            logging.info(
                fonts.colourize(
                    f"[{self}] Global model accuracy: {100 * self.accuracy:.2f}%\n"
                )
            )

    def clients_processed(self) -> None:
        """Additional work to be performed after client reports have been processed."""

    def get_logged_items(self) -> dict:
        """Get items to be logged by the LogProgressCallback class in a .csv file."""
        logged = {
            "round": self.current_round,
            "accuracy": self.accuracy,
            "accuracy_std": self.accuracy_std,
            "elapsed_time": self.wall_time - self.initial_wall_time,
            "processing_time": max(
                (update.report.processing_time for update in self.updates), default=0
            ),
            "comm_time": max(
                (update.report.comm_time for update in self.updates), default=0
            ),
            "round_time": max(
                (
                    update.report.training_time
                    + update.report.processing_time
                    + update.report.comm_time
                    for update in self.updates
                ),
                default=0,
            ),
            "comm_overhead": self.comm_overhead,
        }

        # Add train_loss if available from client reports
        if self.updates and hasattr(self.updates[0].report, "train_loss"):
            # Compute weighted average of train_loss across clients
            total_samples = sum(
                update.report.num_samples
                for update in self.updates
                if update.report.train_loss is not None
            )
            if total_samples > 0:
                weighted_loss = sum(
                    update.report.train_loss * update.report.num_samples
                    for update in self.updates
                    if update.report.train_loss is not None
                )
                logged["train_loss"] = weighted_loss / total_samples
            else:
                logged["train_loss"] = None

        logged.update(evaluation_logging.extract_logged_items(self.trainer))

        return logged

    @staticmethod
    def get_accuracy_mean_std(
        updates: list, *, accuracy_field: str = "accuracy"
    ) -> tuple[float, float]:
        """Weight measured accuracies by sample count, returning NaNs if absent."""
        measured = []
        for update in updates:
            samples = update.report.num_samples
            score = getattr(update.report, accuracy_field, None)
            if samples > 0 and score is not None and math.isfinite(score):
                measured.append((score, samples))
        if not measured:
            return float("nan"), float("nan")

        total = sum(samples for _, samples in measured)
        mean = sum(score * (samples / total) for score, samples in measured)
        variance = sum(
            (score - mean) ** 2 * (samples / total) for score, samples in measured
        )
        return mean, variance**0.5

    def weights_received(self, weights_received):
        """
        Method called after the updated weights have been received.
        """
        return weights_received

    def weights_aggregated(self, updates):
        """
        Method called after the updated weights have been aggregated.
        """
