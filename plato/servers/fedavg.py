"""
A simple federated learning server using federated averaging.
"""

import asyncio
import logging
import math
import os
from typing import TYPE_CHECKING

from plato.algorithms import registry as algorithms_registry
from plato.config import Config
from plato.datasources import registry as datasources_registry
from plato.evaluators.runner import check_configured_evaluation
from plato.processors import registry as processor_registry
from plato.samplers import all_inclusive
from plato.samplers import registry as samplers_registry
from plato.servers import base, evaluation_logging, workers
from plato.servers.strategies.aggregation import FedAvgAggregationStrategy
from plato.servers.strategies.aggregation.fedavg import validate_aggregation_inputs
from plato.servers.strategies.base import AggregationStrategy, visit_time
from plato.trainers import registry as trainers_registry
from plato.trainers.strategies.testing import format_score, metric_for
from plato.utils import fonts

if TYPE_CHECKING:
    from plato.datasources.base import DataSource


def check_target(settings: dict, metric: str) -> float | None:
    """Check the run target against the score produced by the trainer."""
    expected = f"target_{metric}"
    for key in settings:
        if key.startswith("target_") and key not in (
            expected,
            "target_accuracy_std",
            "target_perplexity_std",
        ):
            raise ValueError(
                f"trainer.{key} does not match the test metric '{metric}'. "
                f"Use only trainer.{expected}."
            )
    return settings.get(expected)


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
        self.datasource = None if callable(datasource) else datasource

        self.testset = None
        self.testset_sampler = None
        self.total_samples = 0

        self.total_clients = Config().clients.total_clients
        self.clients_per_round = Config().clients.per_round

        if aggregation_strategy is None:
            aggregation_strategy = FedAvgAggregationStrategy()
        strategy = type(aggregation_strategy)
        if all(
            getattr(strategy, name, None) in (None, getattr(AggregationStrategy, name))
            for name in ("aggregate_weights", "aggregate_deltas")
        ):
            raise TypeError(
                f"{strategy.__name__} must implement aggregate_weights "
                "or aggregate_deltas."
            )
        self.aggregation_strategy = aggregation_strategy

    def configure(self) -> None:
        """Set up the trainer, processors and any test data for this server."""
        super().configure()
        logging.info(
            "[%s] Training with %d %s, %d per round.",
            self,
            self.total_clients,
            "edge servers" if self.is_central else "clients",
            self.clients_per_round,
        )
        self.init_trainer()
        if self.edge_id:
            self.require_trainer().set_client_id(self.edge_id)
        metric, _ = metric_for(self.trainer)
        target = check_target(Config().trainer, metric)
        check_configured_evaluation(
            getattr(self.trainer, "model", None),
            getattr(self.trainer, "tokenizer", None),
        )
        stop = ""
        if target is not None:
            stop = f" or {format_score(self.trainer, target, target=True)}"
        logging.info("Training: %s rounds%s\n", Config().trainer.rounds, stop)

        self.outbound_processor, self.inbound_processor = processor_registry.get(
            "Server", server_id=self.edge_id or os.getpid(), trainer=self.trainer
        )

        # Setup context for aggregation strategy
        self.context.trainer = self.trainer
        self.context.algorithm = self.algorithm

        # Setup aggregation strategy
        self.aggregation_strategy.setup(self.context)

        if self.do_test:
            self._load_test_data()

    def require_datasource(self) -> "DataSource":
        """Open the source on first use, including for training statistics."""
        if self.datasource is None:
            self.datasource = (
                datasources_registry.get(client_id=0)
                if self.custom_datasource is None
                else self.custom_datasource()
            )
        return super().require_datasource()

    def _load_test_data(self) -> None:
        """Open the data for the tests of this server."""
        datasource = self.require_datasource()
        self.testset = datasource.get_test_set()
        sampler = getattr(Config().data, "testset_sampler", None)
        if self.edge_id and sampler:
            # IID takes a one-based partition number. Full-pool samplers know
            # the edge's physical ID and use it to seed their draws.
            index = self.edge_id
            if sampler == "iid":
                index = workers.edge_ids().index(self.edge_id) + 1
            self.testset_sampler = samplers_registry.get(
                datasource, index, testing=True
            )
        elif hasattr(Config().data, "testset_size"):
            self.testset_sampler = all_inclusive.Sampler(datasource, testing=True)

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

    def _validate_aggregation_inputs(self, weights, baseline) -> None:
        """Check sample counts and any backend-specific weight constraints."""
        validate_aggregation_inputs(self.updates, weights)
        validator = getattr(self.algorithm, "validate_weights", None)
        if callable(validator):
            for update, payload in zip(self.updates, weights, strict=True):
                if getattr(update.report, "type", "weights") != "features":
                    validator(payload, baseline, client_id=update.client_id)

    def _client_order(self, weights) -> list:
        """Keep both the raw and transformed weights attached to their client."""
        rows = []
        for update, weight in zip(self.updates, weights, strict=True):
            client_id = getattr(update, "client_id", None)
            reported = getattr(update.report, "client_id", client_id)
            if client_id is not None and reported != client_id:
                raise ValueError(
                    f"Report association changed from client {client_id} to {reported}."
                )
            rows.append((client_id, (update, update.report, update.payload, weight)))
        return rows

    @staticmethod
    def _check_client_order(before, after, *, allow_filter=False) -> None:
        """Allow new objects in place, never a different client's original."""
        originals = {id(obj) for _, objects in before for obj in objects}
        if allow_filter and len(after) < len(before):
            kept = {client for client, _ in after}
            before = [pair for pair in before if pair[0] in kept]
        if len(before) != len(after):
            raise ValueError("Client and payload membership changed.")
        for (client, old), (current, new) in zip(before, after, strict=True):
            reused = originals.intersection(map(id, new))
            if client != current or not reused.issubset(map(id, old)):
                raise ValueError(f"A hook reordered client {client}'s inputs.")

    async def _process_reports(self) -> None:
        """Aggregate a round, evaluate it and notify callbacks."""
        await self._aggregate_reports()
        await self._evaluate_model()
        self.wall_time = self._read_clock()
        self.clients_processed()
        self.callback_handler.call_event("on_clients_processed", self)

    async def _aggregate_reports(self) -> None:
        """Check the reports, then aggregate the weights the hooks accepted."""
        weights, baseline = self._receive_weights()
        await self._aggregate_weights(weights, baseline)

    def _receive_weights(self) -> tuple:
        """Validate the inputs and the result of the receive hook and callbacks."""
        baseline_weights = None
        if callable(getattr(self.algorithm, "validate_weights", None)):
            baseline_weights = self.require_algorithm().extract_weights()
        weights_received = [update.payload for update in self.updates]
        self._validate_aggregation_inputs(weights_received, baseline_weights)
        original = self._client_order(weights_received)

        weights_received = self.weights_received(weights_received)
        self.callback_handler.call_event("on_weights_received", self, weights_received)
        self._validate_aggregation_inputs(weights_received, baseline_weights)
        self._check_client_order(
            original, self._client_order(weights_received), allow_filter=True
        )
        return weights_received, baseline_weights

    async def _aggregate_weights(self, weights_received, baseline_weights) -> None:
        """Let the selector see the reports, then combine and load the weights."""
        received = self._client_order(weights_received)
        self.context.server = self
        self.context.updates = self.updates
        self.context.current_round = self.current_round
        self.client_selection_strategy.on_reports_received(self.updates, self.context)
        self._validate_aggregation_inputs(weights_received, baseline_weights)
        self._check_client_order(received, self._client_order(weights_received))

        algorithm = self.require_algorithm()
        if baseline_weights is None:
            baseline_weights = algorithm.extract_weights()
        strategy = self.aggregation_strategy
        updated_weights = await strategy.aggregate_weights(
            self.updates, baseline_weights, weights_received, self.context
        )
        if updated_weights is None:
            compute_deltas = getattr(algorithm, "compute_weight_deltas", None)
            update_weights = getattr(algorithm, "update_weights", None)
            if not callable(compute_deltas) or not callable(update_weights):
                raise TypeError(
                    "Delta aggregation needs compute_weight_deltas and update_weights."
                )
            deltas_received = compute_deltas(baseline_weights, weights_received)
            self._validate_aggregation_inputs(deltas_received, baseline_weights)
            deltas = await strategy.aggregate_deltas(
                self.updates, deltas_received, self.context
            )
            updated_weights = update_weights(deltas)

        algorithm.load_weights(updated_weights)
        self.total_samples = sum(update.report.num_samples for update in self.updates)
        self.weights_aggregated(self.updates)
        self.callback_handler.call_event("on_weights_aggregated", self, self.updates)

    async def _evaluate_model(self) -> None:
        """Use client reports when server-side testing is disabled."""
        if not self.do_test:
            self.accuracy, self.accuracy_std = self._client_accuracy()
            logging.info(
                "[%s] Average client %s.",
                self,
                format_score(self.trainer, self.accuracy),
            )
            return
        await self._test_global_model()

    def _client_accuracy(self) -> tuple[float, float]:
        """Average reports from rounds in which the clients tested."""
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
        trainer = self.require_trainer()
        trainer.current_round = self.current_round
        self.accuracy = await asyncio.to_thread(
            trainer.test, self.testset, self.testset_sampler
        )
        score = format_score(trainer, self.accuracy)
        logging.info(fonts.colourize(f"[{self}] Global model {score}\n"))

    def clients_processed(self) -> None:
        """Additional work to be performed after client reports have been processed."""

    def get_logged_items(self) -> dict:
        """Get items to be logged by the LogProgressCallback class in a .csv file."""
        logged = {
            "round": self.current_round,
            "accuracy": self.accuracy,
            "accuracy_std": self.accuracy_std,
            "elapsed_time": self.wall_time,
            "processing_time": max(
                (update.report.processing_time for update in self.updates), default=0
            ),
            "comm_time": max(
                (update.report.comm_time for update in self.updates), default=0
            ),
            "round_time": max(
                (visit_time(update.report) for update in self.updates), default=0
            ),
            "comm_overhead": self.comm_overhead,
        }

        # Only clients that report a loss contribute to its weighted mean.
        weighted_loss = total_samples = 0
        for update in self.updates:
            loss = getattr(update.report, "train_loss", None)
            if loss is not None and update.report.num_samples > 0:
                weighted_loss += loss * update.report.num_samples
                total_samples += update.report.num_samples
        logged["train_loss"] = weighted_loss / total_samples if total_samples else None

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
