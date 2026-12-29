"""
Defines the ServerCallback class, which is the abstract base class to be subclassed
when creating new server callbacks.

Defines a default callback to print training progress.
"""

import logging
import os
from abc import ABC
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from plato.config import Config
from plato.utils import csv_processor, fonts
from plato.utils.checkpoint_paths import checkpoint_name


class ServerCallback(ABC):
    """
    The abstract base class to be subclassed when creating new server callbacks.
    """

    def __init__(self):
        """
        Initializer.
        """

    def on_weights_received(self, server, weights_received):
        """
        Event called after the updated weights have been received.
        """

    def on_weights_aggregated(self, server, updates):
        """
        Event called after the updated weights have been aggregated.
        """

    def on_clients_selected(self, server, selected_clients, **kwargs):
        """Called after sending each batch, with all IDs selected for the round."""

    def on_clients_processed(self, server, **kwargs):
        """Additional work to be performed after client reports have been processed."""

    def on_training_will_start(self, server, **kwargs):
        """
        Event called before selecting clients for the first round of training.
        """

    def on_server_will_close(self, server, **kwargs):
        """
        Event called at the start of closing the server.
        """


class ClientModelHistory(ServerCallback):
    """Give simulated clients a shared snapshot directory, separate for each run."""

    def __init__(self) -> None:
        self._directory = TemporaryDirectory(dir=Config().params["model_path"])

    def path_for(self, client_id: int) -> Path:
        """Return the same path for this client on every worker."""
        session_id = Config().params["session_id"]
        name = checkpoint_name(client_id, session_id, suffix=".safetensors")
        return Path(self._directory.name) / name

    def on_server_will_close(self, server: Any, **kwargs: Any) -> None:
        # The server exits without running Python finalizers.
        self._directory.cleanup()


class LogProgressCallback(ServerCallback):
    """
    A callback which prints a message when needed.
    """

    def __init__(self):
        super().__init__()

        recorded_items = Config().params["result_types"]
        self.recorded_items = [x.strip() for x in recorded_items.split(",")]

        # Every start of a run writes files of its own
        result_path = Config().params["result_path"]
        self.result_csv_file = csv_processor.create_results_csv(
            result_path, self.recorded_items
        )
        self.accuracy_csv_file: str | None = None
        if getattr(Config().clients, "do_test", False) and getattr(
            getattr(Config(), "results", None), "record_clients_accuracy", False
        ):
            stem = self.result_csv_file.removesuffix(".csv")
            self.accuracy_csv_file = f"{stem}_accuracy.csv"
            csv_processor.initialize_csv(
                self.accuracy_csv_file, ["round", "client_id", "accuracy"], result_path
            )

        logging.info(
            fonts.colourize(
                f"[{os.getpid()}] Logging runtime results to: {self.result_csv_file}."
            )
        )

    def _ensure_evaluation_columns(self, logged_items: dict[str, object]) -> None:
        """Expand the CSV schema when new structured evaluation metrics appear."""
        additional_columns = [
            item
            for item in logged_items
            if item.startswith("evaluation_") and item not in self.recorded_items
        ]
        if not additional_columns:
            return

        self.recorded_items.extend(additional_columns)
        csv_processor.expand_csv_columns(self.result_csv_file, additional_columns)

    def on_weights_received(self, server, weights_received):
        """
        Event called after the updated weights have been received.
        """
        logging.info("[%s] Updated weights have been received.", server)

    def on_weights_aggregated(self, server, updates):
        """
        Event called after the updated weights have been aggregated.
        """
        logging.info("[%s] Finished aggregating updated weights.", server)

    def on_clients_processed(self, server, **kwargs):
        """Additional work to be performed after client reports have been processed."""
        # Record results into a .csv file
        logged_items = server.get_logged_items()
        self._ensure_evaluation_columns(logged_items)
        new_row = []
        for item in self.recorded_items:
            item_value = logged_items.get(item)
            new_row.append(item_value)

        csv_processor.write_csv(self.result_csv_file, new_row)

        if self.accuracy_csv_file is not None:
            # Updates the log for client test accuracies
            for update in server.updates:
                accuracy_row = [
                    server.current_round,
                    update.client_id,
                    update.report.accuracy,
                ]
                csv_processor.write_csv(self.accuracy_csv_file, accuracy_row)

        logging.info("[%s] All client reports have been processed.", server)

    def on_training_will_start(self, server, **kwargs):
        """
        Event called before selecting clients for the first round of training.
        """
        logging.info("[%s] Starting training.", server)

    def on_server_will_close(self, server, **kwargs):
        """
        Event called at the start of closing the server.
        """
        logging.info("[%s] Closing the server.", server)
