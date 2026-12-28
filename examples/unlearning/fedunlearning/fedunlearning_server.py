"""
A customized server for federated unlearning.

Federated unlearning allows clients to proactively erase their data from a trained model. The model
will be retrained from scratch during the unlearning process.

This retraining workflow is related to the paper below. For the original
AdaHessian variant, see https://platodocs.netlify.app/examples/archived/#adahessian

Liu et al., "The Right to be Forgotten in Federated Learning: An Efficient Realization with Rapid
Retraining," in Proc. INFOCOM, 2022.

Reference: https://arxiv.org/abs/2203.07320
"""

import logging
import math
import os

import torch
from lib_mia import mia_server

from plato.config import Config
from plato.servers.strategies.aggregation.fedavg import FedAvgAggregationStrategy


class RetrainingAwareAggregationStrategy(FedAvgAggregationStrategy):
    """Aggregation strategy that skips stale updates during retraining."""

    def __init__(self, *, fallback_to_original: bool):
        super().__init__()
        self._fallback_to_original = fallback_to_original

    async def aggregate_deltas(self, updates, deltas_received, context):
        server = getattr(context, "server", None)
        if server is None or not getattr(server, "retraining", False):
            return await super().aggregate_deltas(updates, deltas_received, context)

        current_round = getattr(server, "current_round", 0)
        filtered_pairs = [
            (update, delta)
            for update, delta in zip(updates, deltas_received)
            if getattr(update, "staleness", 0) <= current_round
        ]

        if not filtered_pairs:
            if self._fallback_to_original:
                return await super().aggregate_deltas(updates, deltas_received, context)

            zero_delta = self._zero_delta(
                context, deltas_received[0] if deltas_received else None
            )
            if zero_delta is not None:
                return zero_delta
            return {}

        filtered_updates, filtered_deltas = map(list, zip(*filtered_pairs))

        return await super().aggregate_deltas(
            filtered_updates,
            filtered_deltas,
            context,
        )


class Server(mia_server.Server):
    """Replay training from the first round that used a requester's deleted data."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
    ):
        if Config().args.resume:
            raise SystemExit(
                "FedUnlearning checkpoints omit client selection and rollback history. "
                "Start the run again without --resume."
            )
        if not getattr(Config().server, "synchronous", True):
            raise SystemExit(
                "FedUnlearning cannot run with server.synchronous = false: after the "
                "rollback, late updates could bring back the deleted data."
            )

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
        )
        self.aggregation_strategy = RetrainingAwareAggregationStrategy(
            fallback_to_original=False
        )

        self.retraining = False

        # A dictionary that maps client IDs to the first round when the server selected it
        self.round_first_selected = {}
        # A dictionary that maps client IDs to their sample indices
        self.sample_indices = {}

    def customize_server_response(self, server_response: dict, client_id: int) -> dict:
        """Tell each worker when the server is replaying earlier rounds."""
        response = super().customize_server_response(server_response, client_id)
        response["retraining"] = self.retraining
        return response

    def clients_selected(self, selected_clients):
        """Remembers the first round that a particular client ID was selected."""
        for client_id in selected_clients:
            if client_id not in self.round_first_selected:
                self.round_first_selected[client_id] = self.current_round

    def training_will_start(self) -> None:
        """Additional tasks before selecting clients for the first round of training."""
        super().training_will_start()

        # Saving a checkpoint for round #0 before any training starts,
        # useful if we need to roll back to the very beginning, such as
        # in the federated unlearning process
        self.save_to_checkpoint()

    def clients_processed(self):
        """Enters the retraining phase if a specific set of conditions are satisfied."""
        super().clients_processed()

        # MIA evaluation after unlearning
        if (
            hasattr(Config().server, "mia_eval")
            and Config().server.mia_eval
            and self.current_round == Config().server.mia_eval_round
            and self.retraining
        ):
            self._perform_mia()

        clients_to_delete = Config().clients.clients_requesting_deletion

        if (
            self.current_round == Config().clients.data_deletion_round
        ) and not self.retraining:
            # Clients first selected this round already excluded the deleted samples.
            earliest_round = self.current_round

            for client_id, first_round in self.round_first_selected.items():
                if client_id in clients_to_delete and first_round < earliest_round:
                    self.retraining = True
                    earliest_round = first_round

            if self.retraining:
                self.current_round = earliest_round - 1

                logging.info(
                    "[%s] Data deleted. Retraining from the states after round #%s.",
                    self,
                    self.current_round,
                )

                # Loading the saved model on the server for starting the retraining phase
                checkpoint_path = Config.params["checkpoint_path"]

                model_name = (
                    Config().trainer.model_name
                    if hasattr(Config().trainer, "model_name")
                    else "custom"
                )
                filename = f"checkpoint_{model_name}_{self.current_round}.safetensors"
                trainer = getattr(self, "trainer", None)
                load_model = getattr(trainer, "load_model", None)
                if not callable(load_model):
                    raise AttributeError(
                        "FedUnlearningServer requires a trainer with load_model()."
                    )
                load_model(filename, checkpoint_path)
                # The restored model has no score yet; NaN never meets a target.
                self.accuracy = math.nan

                logging.info(
                    "[Server #%d] Model used for the retraining phase loaded from %s.",
                    os.getpid(),
                    checkpoint_path,
                )

                if (
                    hasattr(Config().clients, "exact_retrain")
                    and Config().clients.exact_retrain
                ):
                    # Loading the PRNG states on the server in preparation for the retraining phase
                    logging.info(
                        "[Server #%d] Random states after round #%s restored for exact retraining.",
                        os.getpid(),
                        self.current_round,
                    )

                    self._restore_random_states(self.current_round, checkpoint_path)
