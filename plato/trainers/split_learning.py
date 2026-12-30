"""
A federated learning trainer using split learning with composable architecture.

Reference:

Vepakomma, et al., "Split Learning for Health: Distributed Deep Learning without Sharing
Raw Patient Data," in Proc. AI for Social Good Workshop, affiliated with ICLR 2018.

https://arxiv.org/pdf/1812.00564.pdf

Chopra, Ayush, et al. "AdaSplit: Adaptive Trade-offs for Resource-constrained Distributed
Deep Learning." arXiv preprint arXiv:2112.01637 (2021).

https://arxiv.org/pdf/2112.01637.pdf
"""

import logging
import math
import os

import torch

from plato.config import Config
from plato.datasources import feature
from plato.samplers import all_inclusive
from plato.samplers.sampler_utils import torch_sampler
from plato.trainers import optimizers
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.base import (
    TestingStrategy,
    TrainingContext,
    TrainingStepStrategy,
)
from plato.trainers.strategies.optimizer import DefaultOptimizerStrategy


class SplitLearningTrainingStepStrategy(TrainingStepStrategy):
    """
    Training step strategy for split learning.

    This strategy implements the split learning protocol:
    - Client: Forward to cut layer, backprop with gradients from server
    - Server: Forward from cut layer, compute loss and gradients
    """

    def training_step(
        self,
        model,
        optimizer,
        examples,
        labels,
        loss_criterion,
        context: TrainingContext,
    ):
        """
        Perform one split learning training step.

        Args:
            model: The model to train
            optimizer: The optimizer
            examples: Input batch (already moved to device)
            labels: Target labels (already moved to device)
            loss_criterion: Loss computation function
            context: Training context

        Returns:
            Loss value for this step
        """
        trainer = context.state["trainer"]
        if context.client_id == 0:
            return self._server_train_step(
                optimizer, examples, labels, context, trainer
            )
        return self._client_train_step(optimizer, context, trainer)

    def _client_train_step(self, optimizer, context, trainer):
        """Complete the client side training with gradients from server."""
        optimizer.zero_grad()
        outputs = trainer.cut_output
        trainer.cut_output = None

        # Backpropagate with gradients from the server
        gradients = trainer.gradients[0] if trainer.gradients else None
        if gradients is None:
            logging.warning("[Client #%d] Gradients from server is None.", os.getpid())
        else:
            gradients = gradients.to(context.device)
            outputs.backward(gradients)
            optimizer.step()

        # No loss value on the client side
        loss = torch.zeros(1)
        return loss

    def _server_train_step(self, optimizer, examples, labels, context, trainer):
        """The training loop on the server."""
        optimizer.zero_grad()

        loss, grad, _ = trainer.server_forward_from((examples, labels), context.config)
        loss = loss.detach().cpu()
        trainer.cut_layer_grad = [grad.detach().cpu() if grad is not None else None]
        optimizer.step()

        logging.warning(
            "[Server #%d] Gradients computed with training loss: %.4f",
            os.getpid(),
            loss,
        )

        return loss


class SplitLearningTestingStrategy(TestingStrategy):
    """
    Testing strategy for split learning models.

    This strategy implements the split learning test protocol where
    the model is tested as a whole (not split across client/server).
    """

    def test_model(self, model, config, testset, sampler, context):
        """
        Test the split learning model.

        Args:
            model: The model to test
            config: Testing configuration dictionary
            testset: Test dataset
            sampler: Optional data sampler for test set
            context: Training context

        Returns:
            Test accuracy as float
        """
        batch_size = config["batch_size"]
        test_loader = torch.utils.data.DataLoader(
            testset,
            batch_size=batch_size,
            shuffle=False,
            sampler=torch_sampler(sampler),
        )

        correct = 0
        total = 0

        model.to(context.device)
        model.eval()

        with torch.no_grad():
            for examples, labels in test_loader:
                examples, labels = (
                    examples.to(context.device),
                    labels.to(context.device),
                )
                outputs = model(examples)

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total if total else 0.0
        return accuracy


# pylint:disable=too-many-instance-attributes
class Trainer(ComposableTrainer):
    """Train the front or back of a split model, one batch at a time."""

    supports_local_steps = False

    def __init__(self, model=None, callbacks=None):
        super().__init__(
            model=model,
            callbacks=callbacks,
            optimizer_strategy=DefaultOptimizerStrategy(self._round_optimizer),
            training_step_strategy=SplitLearningTrainingStepStrategy(),
            testing_strategy=SplitLearningTestingStrategy(),
        )
        self.context.state["trainer"] = self

        # Client side variables
        self.training_samples = None
        self.cut_output = None
        self.gradients = None
        self.data_loader = None

        # Server side variables
        self.cut_layer_grad = []

        # Position in the learning rate schedule
        self._batches = 0
        self._epoch_batches = 1
        self._epochs = 1

    def start_turn(self, current_round: int, num_samples: int) -> None:
        """Start a client's turn: a new optimizer and its place in the schedule.

        The server and the client call this in the same round, so both halves of
        the model always use the same learning rate.
        """
        config = Config()
        iterations = getattr(config.clients, "iteration", 1)
        turn, turns = 0, 1
        if getattr(config.trainer, "global_lr_scheduler", False):
            # A turn takes one round for each batch and one for the weights.
            turn = max(current_round - 1, 0) // (iterations + 1)
            turns = math.ceil(config.trainer.rounds / (iterations + 1))
        self.optimizer = None
        self.cut_layer_grad = []
        self._batches = turn * iterations
        self._epoch_batches = max(math.ceil(num_samples / config.trainer.batch_size), 1)
        self._epochs = math.ceil(turns * iterations / self._epoch_batches)

    def train_model(self, config, trainset, sampler, **kwargs):
        """Train on one batch, once, at the rate of the epoch it belongs to."""
        config = {**config, "epochs": 1}
        if "lr_scheduler" in config:
            # Each call builds the schedule anew. A run-wide schedule with one
            # round per epoch then puts this batch at its place.
            config.update(global_lr_scheduler=True, rounds=self._epochs)
        self.current_round = self._batches // self._epoch_batches + 1
        self._batches += 1
        try:
            return super().train_model(config, trainset, sampler, **kwargs)
        finally:
            # A process that tests the model cannot receive every schedule.
            self.lr_scheduler = None
            self.context.state.pop("optimizer", None)

    def _round_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        if self.optimizer is None:
            return optimizers.get(model)
        for group in self.optimizer.param_groups:
            group["lr"] = group.get("initial_lr", group["lr"])
        return self.optimizer

    def get_train_samples(self, batch_size, trainset, sampler):
        """
        Get a batch of training samples to extract feature.

        The trainer has to save these samples to complete training later.

        Arguments:
            batch_size: Batch size
            trainset: Training dataset
            sampler: Data sampler

        Returns:
            Training samples
        """
        data_loader = torch.utils.data.DataLoader(
            dataset=trainset, shuffle=False, batch_size=batch_size, sampler=sampler
        )
        data_loader = iter(data_loader)
        self.training_samples = next(data_loader)

        # Wrap the training samples with datasource and sampler to be fed into Plato trainer
        self.training_samples = self.process_training_samples_before_retrieving(
            self.training_samples
        )
        return self.training_samples

    def retrieve_train_samples(self):
        """
        Retrieve the training samples to complete client training.

        Returns:
            Tuple of (datasource, sampler)
        """
        samples = feature.DataSource([[self.training_samples]])
        sampler = all_inclusive.Sampler(samples)

        return samples, sampler

    def load_gradients(self, gradients):
        """
        Load the gradients which will be used to complete client training.

        Arguments:
            gradients: Gradients from server
        """
        self.gradients = gradients

    # API functions for split learning - can be overridden by subclasses

    def process_training_samples_before_retrieving(self, training_samples):
        """
        Process training samples before completing retrieving samples.

        Override this in subclasses for custom preprocessing.

        Arguments:
            training_samples: Raw training samples

        Returns:
            Processed training samples
        """
        # The feature datasource treats lists as collections of batches.
        return tuple(training_samples)

    def process_samples_before_client_forwarding(self, examples):
        """
        Process the examples before client conducting forwarding.

        Override this in subclasses for custom preprocessing.

        Arguments:
            examples: Input examples

        Returns:
            Tuple of (processed_examples, batch_size)
        """
        return examples, examples.size(0)

    # pylint:disable=unused-argument
    def server_forward_from(self, batch, config):
        """
        The event for server completing training by forwarding from intermediate features.

        Users may override this function for training different models with split learning.

        Arguments:
            batch: the batch of inputs for forwarding
            config: training configuration

        Returns:
            Tuple of (loss, grad, batch_size):
                - loss: the calculated loss
                - grad: the gradients over the intermediate feature
                - batch_size: the batch size of the current sample
        """
        model = self._require_model()
        inputs, target = batch
        batch_size = inputs.size(0)
        inputs = inputs.detach().requires_grad_(True)
        forward_from = getattr(model, "forward_from", None)
        if not callable(forward_from):
            raise RuntimeError(
                "Model does not implement forward_from for split learning."
            )
        outputs = forward_from(inputs)

        # Get loss criterion from strategy
        loss = self.loss_strategy.compute_loss(outputs, target, self.context)
        loss.backward()
        grad = inputs.grad

        return loss, grad, batch_size

    def update_weights_before_cut(self, current_weights, weights):
        """
        Update the weights before cut layer.

        Called when testing accuracy in trainer.

        Arguments:
            current_weights: the current weights extracted by the algorithm
            weights: the weights to load

        Returns:
            Updated current weights of the model
        """
        model = self._require_model()
        layers = getattr(model, "layers", None)
        cut_layer = getattr(model, "cut_layer", None)
        if layers is None or cut_layer is None:
            raise RuntimeError(
                "Split learning model must expose layers and cut_layer attributes."
            )
        if not hasattr(layers, "index"):
            raise RuntimeError("Model layers attribute must support index().")
        cut_layer_idx = layers.index(cut_layer)

        # forward_to includes the cut module, its submodules and their buffers.
        client_layers = set(layers[: cut_layer_idx + 1])
        for name in current_weights:
            if name.partition(".")[0] in client_layers:
                current_weights[name] = weights[name]

        return current_weights

    def forward_to_intermediate_feature(self, inputs, targets):
        """
        The process to forward to get intermediate feature on the client.

        Arguments:
            inputs: the inputs for the model on the clients
            targets: the targets to get of the whole model

        Returns:
            Tuple of (outputs, targets):
                - outputs: the intermediate feature
                - targets: the targets to get of the whole model
        """
        model = self._require_model()
        forward_to = getattr(model, "forward_to", None)
        if not callable(forward_to):
            raise RuntimeError(
                "Model does not implement forward_to for split learning."
            )
        inputs, _ = self.process_samples_before_client_forwarding(inputs)
        # Replaying the batch would update BatchNorm twice and resample dropout.
        self.cut_output = forward_to(inputs)
        return self.cut_output.detach().cpu(), targets.detach().cpu()
