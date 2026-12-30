"""
Defines the TrainerCallback class, which is the abstract base class to be subclassed
when creating new trainer callbacks.

Defines a default callback to print training progress.
"""

import logging
import os
from abc import ABC
from typing import Any

import numpy as np

from plato.samplers.sampler_utils import count_samples
from plato.trainers.base import reports_train_loss
from plato.utils import fonts


class TrainerCallback(ABC):
    """
    The abstract base class to be subclassed when creating new trainer callbacks.
    """

    def on_train_run_start(self, trainer, config, **kwargs):
        """
        Event called at the start of training run.
        """

    def on_train_run_end(self, trainer, config, **kwargs):
        """
        Event called at the end of training run.
        """

    def on_train_epoch_start(self, trainer, config, **kwargs):
        """
        Event called at the beginning of a training epoch.
        """

    def on_train_step_start(self, trainer, config, batch, **kwargs):
        """
        Event called at the beginning of a training step.

        :param batch: the current batch of training data.
        """

    def on_train_step_end(self, trainer, config, batch, loss, **kwargs):
        """
        Event called at the end of a training step.

        :param batch: the current batch of training data.
        :param loss: the loss computed in the current batch.
        """

    def on_train_epoch_end(self, trainer, config, **kwargs):
        """
        Event called at the end of a training epoch.
        """

    def on_test_outputs(self, trainer, outputs, **kwargs):
        """
        Event called to process model outputs during testing.

        :param outputs: the raw model outputs
        :return: processed outputs (default: unchanged)
        """
        return outputs


class LogProgressCallback(TrainerCallback):
    """
    A callback which prints a message at the start of each epoch, and at the end of each step.
    """

    def on_train_run_start(self, trainer, config, **kwargs):
        """
        Event called at the start of training run.
        """
        num_samples = count_samples(trainer.sampler, trainer.trainset)
        message = f"Loading the dataset with size {num_samples}."

        if trainer.client_id == 0:
            logging.info(
                "[Server #%s] %s",
                os.getpid(),
                message,
            )
        else:
            logging.info(
                "[Client #%d] %s",
                trainer.client_id,
                message,
            )

    def on_train_epoch_start(self, trainer, config, **kwargs):
        """
        Event called at the beginning of a training epoch.
        """
        if trainer.client_id == 0:
            logging.info(
                fonts.colourize(
                    f"[Server #{os.getpid()}] Started training epoch {trainer.current_epoch}."
                )
            )
        else:
            logging.info(
                fonts.colourize(
                    f"[Client #{trainer.client_id}] Started training epoch {trainer.current_epoch}."
                )
            )

    def on_train_step_end(self, trainer, config, batch=None, loss=None, **kwargs):
        """
        Event called at the end of a training step.

        :param batch: the current batch of training data.
        :param loss: the loss computed in the current batch.
        """
        if not reports_train_loss(trainer):
            return
        log_interval = 10

        loss_value = self._extract_scalar(loss)
        should_log = (
            isinstance(batch, int) and log_interval > 0 and batch % log_interval == 0
        )

        if should_log:
            total_batches = self._total_batches(trainer)
            if trainer.client_id == 0:
                logging.info(
                    "[Server #%d] Epoch: [%d/%d][%d/%s]\tLoss: %s",
                    os.getpid(),
                    trainer.current_epoch,
                    config["epochs"],
                    batch,
                    total_batches,
                    loss_value,
                )
            else:
                logging.info(
                    "[Client #%d] Epoch: [%d/%d][%d/%s]\tLoss: %s",
                    trainer.client_id,
                    trainer.current_epoch,
                    config["epochs"],
                    batch,
                    total_batches,
                    loss_value,
                )

    @staticmethod
    def _extract_scalar(loss: Any) -> str:
        """Best effort conversion of backend-specific loss tensors to a string."""
        if loss is None:
            return "n/a"

        candidate = loss

        if hasattr(candidate, "item") and callable(candidate.item):
            try:
                candidate = candidate.item()
            except (TypeError, ValueError):
                pass

        if hasattr(candidate, "to_host"):
            candidate = candidate.to_host()

        if hasattr(candidate, "__array__"):
            np_value = np.asarray(candidate)
            if np_value.size == 1:
                candidate = np_value.item()

        try:
            return f"{float(candidate):.6f}"
        except (TypeError, ValueError):
            return str(candidate)

    @staticmethod
    def _total_batches(trainer) -> str:
        """Return the total number of batches if known."""
        train_loader = getattr(trainer, "train_loader", None)
        if train_loader is not None and hasattr(train_loader, "__len__"):
            try:
                return str(len(train_loader))
            except TypeError:
                return "?"
        return "?"
