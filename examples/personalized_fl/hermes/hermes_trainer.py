"""
The trainer used by clients using Hermes.

This trainer uses the composable trainer architecture with a custom callback
to implement structured pruning for personalized federated learning.
"""

import logging
from typing import Any

import hermes_pruning as pruning
from torch.nn import Module
from torch.nn.utils import prune

from plato.callbacks.trainer import TrainerCallback
from plato.config import Config
from plato.datasources import registry as datasources_registry
from plato.trainers import basic
from plato.trainers.strategies.base import ModelUpdateStrategy, TrainingContext
from plato.trainers.strategies.testing import format_score


class HermesMask(ModelUpdateStrategy):
    """Keep the mask with the same accepted model that produced it."""

    private_state_name = "hermes"

    def get_private_state(self, context: TrainingContext) -> Any:
        return context.state["hermes_mask"]

    def load_private_state(self, state: Any, context: TrainingContext) -> None:
        context.state["hermes_mask"] = state

    def on_train_cleanup(self, context: TrainingContext, successful: bool) -> None:
        if not successful and context.model is not None:
            # A failed step may leave torch's pruning reparameterization installed.
            remove_masks(context.model)


def remove_masks(model: Module) -> None:
    """Restore ordinary state dict keys for the next broadcast."""
    for layer in model.modules():
        if hasattr(layer, "weight_mask"):
            prune.remove(layer, "weight")


class HermesPruningCallback(TrainerCallback):
    """
    Callback implementing Hermes structured pruning functionality.

    Handles:
    - Evaluating model accuracy to decide whether to prune
    - Conducting structured pruning based on accuracy threshold
    - Applying and saving pruning masks
    - Making pruning permanent after training
    """

    def __init__(self):
        """Initialize Hermes pruning state."""
        self.pruning_target = Config().clients.pruning_target * 100
        self.pruned_amount = 0
        self.pruning_rate = Config().clients.pruning_amount * 100
        self.datasource = None
        self.testset = None
        self.need_prune = False
        self.accuracy_threshold = (
            Config().clients.accuracy_threshold
            if hasattr(Config().clients, "accuracy_threshold")
            else 0.5
        )

    def on_train_run_start(self, trainer, config, **kwargs):
        """Conduct pruning if needed before training."""
        # Evaluate if structured pruning should be conducted
        self.datasource = datasources_registry.get(client_id=trainer.client_id)
        self.testset = self.datasource.get_test_set()
        logging.info(
            "[Client #%d] Testing the model for prune decision.", trainer.client_id
        )
        accuracy = trainer.test_model(config, self.testset, None)
        mask = trainer.context.state["hermes_mask"]
        self.pruned_amount = pruning.compute_pruned_amount(trainer.model, mask)

        if mask is not None:
            pruning.apply_mask(trainer.model, list(mask), trainer.device)

        # Send the model to the device used for training
        trainer.model.to(trainer.device)
        trainer.model.train()

        logging.info(
            "[Client #%d] Pruning test %s",
            trainer.client_id,
            format_score(trainer, accuracy),
        )

        if (
            accuracy >= self.accuracy_threshold
            and self.pruned_amount < self.pruning_target
        ):
            logging.info(
                "[Client #%d] Conducting structured pruning.", trainer.client_id
            )

            remaining = self.pruning_target - self.pruned_amount
            if remaining < self.pruning_rate:
                mask = pruning.structured_pruning(
                    trainer.model, remaining / 100, adjust_rate=self.pruned_amount
                )
            else:
                rate = self.pruning_rate / (100 - self.pruned_amount)
                mask = pruning.structured_pruning(trainer.model, rate)

            trainer.context.state["hermes_mask"] = mask
            self.need_prune = True
        else:
            logging.info("[Client #%d] No need to prune.", trainer.client_id)
            self.need_prune = False

    def on_train_run_end(self, trainer, config, **kwargs):
        """Make pruning permanent if it was conducted."""
        mask = trainer.context.state["hermes_mask"]
        if mask is not None:
            remove_masks(trainer.model)
            self.pruned_amount = pruning.compute_pruned_amount(trainer.model, mask)
            logging.info(
                "[Client #%d] Pruned Amount: %.2f%%",
                trainer.client_id,
                self.pruned_amount,
            )


class Trainer(basic.Trainer):
    """
    A federated learning trainer using Hermes algorithm.

    This trainer implements structured pruning for personalized federated learning.
    It evaluates model accuracy at the start of each training round and conducts
    pruning if the accuracy threshold is met and the pruning target is not yet reached.

    It uses the composable trainer architecture with a callback for pruning management.
    """

    def __init__(self, model=None, callbacks=None):
        """
        Initialize the Hermes trainer with pruning callback.

        Arguments:
            model: The model to train
            callbacks: List of callback classes or instances
        """
        # Create Hermes pruning callback
        hermes_callback = HermesPruningCallback()

        # Combine with provided callbacks
        all_callbacks = [hermes_callback]
        if callbacks is not None:
            all_callbacks.extend(callbacks)

        # Initialize parent trainer with combined callbacks
        super().__init__(model=model, callbacks=all_callbacks)
        self.model_update_strategy = HermesMask()
