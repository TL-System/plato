"""
Differentially private federated learning trainer using composable architecture.

This module provides a differential privacy trainer that uses the composable
trainer pattern with custom strategies and callbacks instead of inheritance.
"""

import copy
import logging
import time
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
from opacus import GradSampleModule
from opacus.accountants.utils import get_noise_multiplier
from opacus.optimizers import DPOptimizer
from opacus.privacy_engine import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus.validators import ModuleValidator
from torch.utils.data import DataLoader, Subset

from plato.callbacks.trainer import TrainerCallback
from plato.config import Config
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.base import (
    DataLoaderStrategy,
    ModelUpdateStrategy,
    OptimizerStrategy,
    TrainingContext,
    TrainingStepStrategy,
)
from plato.trainers.strategies.lr_scheduler import create_scheduler
from plato.utils.checkpoint_paths import checkpoint_name

# The noise search depends only on public training parameters, not client state.
_noise_multiplier = lru_cache()(get_noise_multiplier)


class DifferentialPrivacyCallback(TrainerCallback):
    """
    Callback to handle differential privacy setup and cleanup.

    PrivacyEngine owns wrapping. This callback releases its hooks at run end.
    """

    def on_train_run_start(self, trainer, config, **kwargs):
        """Synchronize the plain model before PrivacyEngine wraps it."""
        trainer.context.model = trainer.model
        trainer.model_state_dict = None

    def on_train_run_end(self, trainer, config, **kwargs):
        """
        Clean up GradSampleModule wrapper from state dict.

        After GradSampleModule conversion, state_dict names have a '_module' prefix.
        We need to save weights with the original layer names without the prefix.
        """
        if isinstance(trainer.model, GradSampleModule):
            trainer.model = trainer.model.to_standard_module()
        trainer.context.model = trainer.model
        trainer.model_state_dict = None

        logging.info(
            "[Client #%s] Cleaned up GradSampleModule wrapper from state dict.",
            trainer.client_id,
        )


class DPDataLoaderStrategy(DataLoaderStrategy):
    """
    Data loader strategy for differential privacy.

    Creates a data loader using a Subset of the original dataset
    (based on the sampler) to enable Opacus poisson sampling.
    """

    @staticmethod
    def _extract_subset_indices(trainset, sampler):
        """Resolve sampler into explicit subset indices for Opacus compatibility."""
        if sampler is None:
            return None

        # Direct iterable of indices (list, tuple, range, etc.)
        if isinstance(sampler, (list, tuple, range)):
            return list(sampler)

        # Plato sampler implementations often expose subset_indices for reuse.
        if hasattr(sampler, "subset_indices"):
            return list(sampler.subset_indices)

        # Torch samplers may expose the indices attribute directly.
        if hasattr(sampler, "indices"):
            try:
                return list(sampler.indices)
            except TypeError:
                pass

        # Plato sampler objects provide get() -> torch Sampler.
        if hasattr(sampler, "get"):
            return DPDataLoaderStrategy._extract_subset_indices(trainset, sampler.get())

        # Torch sampler instance (e.g., SubsetRandomSampler).
        if isinstance(sampler, torch.utils.data.Sampler):
            try:
                return list(iter(sampler))
            except TypeError:
                pass

        # Last resort: treat it as an iterable.
        if isinstance(sampler, Iterable):
            return list(iter(sampler))

        raise TypeError(
            f"Unsupported sampler type {type(sampler)!r} for DP data loader."
        )

    def create_train_loader(
        self, trainset, sampler, batch_size: int, context: TrainingContext
    ) -> DataLoader:
        """
        Create data loader using Subset for DP compatibility.

        Args:
            trainset: Training dataset
            sampler: Data sampler (will be used to create subset, not for DataLoader)
            batch_size: Batch size
            context: Training context

        Returns:
            DataLoader without sampler (Opacus will add poisson sampling)
        """
        indices = self._extract_subset_indices(trainset, sampler)

        # Create a Subset only when indices can be resolved.
        if indices is not None:
            trainset_subset = Subset(trainset, indices)
        else:
            trainset_subset = trainset

        # Create DataLoader without sampler - Opacus will recreate it with poisson sampling
        return DataLoader(
            dataset=trainset_subset, shuffle=False, batch_size=batch_size, sampler=None
        )


class DPOptimizerStrategy(OptimizerStrategy):
    """
    Optimizer strategy that wraps the optimizer with Opacus PrivacyEngine.

    This strategy creates a privacy engine and makes the optimizer, model,
    and data loader differentially private.
    """

    def __init__(
        self,
        target_epsilon: float = 10.0,
        target_delta: float = 1e-5,
        max_grad_norm: float = 1.0,
        max_physical_batch_size: int = 128,
    ):
        """
        Initialize DP optimizer strategy.

        Args:
            target_epsilon: Target epsilon for differential privacy
            target_delta: Target delta for differential privacy
            max_grad_norm: Maximum gradient norm for clipping
            max_physical_batch_size: Maximum physical batch size for memory management
        """
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        self.max_grad_norm = max_grad_norm
        self.max_physical_batch_size = max_physical_batch_size
        self.privacy_engine = None

    def create_optimizer(
        self, model: torch.nn.Module, context: TrainingContext
    ) -> torch.optim.Optimizer:
        """
        Create and wrap optimizer with PrivacyEngine.

        Args:
            model: The model to optimize
            context: Training context

        Returns:
            Optimizer wrapped with differential privacy
        """
        # Import locally to get the optimizer from registry
        from plato.trainers import optimizers

        # Create base optimizer
        optimizer = optimizers.get(model)

        # Get config values, with defaults
        config = context.config
        target_epsilon = config.get("dp_epsilon", self.target_epsilon)
        target_delta = config.get("dp_delta", self.target_delta)
        max_grad_norm = config.get("dp_max_grad_norm", self.max_grad_norm)
        total_epochs = config["epochs"] * config["rounds"]
        algorithm = Config().algorithm
        if algorithm.get("cross_silo"):
            total_epochs *= algorithm.local_rounds

        # Get train loader from context
        train_loader = context.state.get("train_loader")
        if train_loader is None:
            raise ValueError("Train loader must be created before optimizer")

        logging.info(
            "[Client #%s] Using differential privacy during training.",
            context.client_id,
        )

        # Create privacy engine
        if self.privacy_engine is None:
            self.privacy_engine = PrivacyEngine(accountant="rdp", secure_mode=False)

        # Budget for every round using Opacus' logical Poisson sampling rate.
        batches = len(train_loader)
        noise_multiplier = _noise_multiplier(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            sample_rate=1 / batches,
            steps=batches * total_epochs,
            accountant=self.privacy_engine.accountant.mechanism(),
        )
        private_result = self.privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
        )

        if not isinstance(private_result, (list, tuple)) or len(private_result) < 3:
            raise RuntimeError("Unexpected result from PrivacyEngine.make_private.")

        private_model, private_optimizer, private_train_loader = private_result[:3]
        if not isinstance(private_model, nn.Module):
            raise RuntimeError("PrivacyEngine did not return a wrapped model")
        context.state["privacy_engine_metadata"] = private_result[3:]

        # Update context with private train loader
        context.state["train_loader"] = private_train_loader
        context.state["max_physical_batch_size"] = self.max_physical_batch_size

        # Update model in context (it's now wrapped by privacy engine)
        context.model = private_model

        return private_optimizer


class DPAccountingStateStrategy(ModelUpdateStrategy):
    """Return Opacus accounting from successful workers to their logical client.

    Each accountant tracks actual participation in memory across rounds and
    reassignment. Its history does not survive application restarts.
    """

    def __init__(self, optimizer_strategy: DPOptimizerStrategy):
        self.optimizer_strategy = optimizer_strategy
        self._client_id = 0
        self._client_states: dict[int, Any] = {}

    @property
    def requires_worker_state(self) -> bool:
        return True

    def on_train_end(self, context: TrainingContext) -> None:
        """Report cumulative sample-level spend for this logical client."""
        engine = self.optimizer_strategy.privacy_engine
        if engine is None:
            raise RuntimeError("DP worker has no privacy accountant.")
        delta = context.config.get("dp_delta", self.optimizer_strategy.target_delta)
        logging.info(
            "[Client #%s] Round %s cumulative epsilon=%.6f at delta=%s.",
            context.client_id,
            context.current_round,
            engine.get_epsilon(delta),
            delta,
        )

    def get_worker_state(self, context: TrainingContext) -> Any:
        engine = self.optimizer_strategy.privacy_engine
        if engine is None:
            raise RuntimeError("DP worker has no privacy accountant.")
        return copy.deepcopy(engine.accountant.state_dict())

    def load_worker_state(self, state: Any, context: TrainingContext) -> None:
        if not isinstance(state, dict):
            raise ValueError("DP worker accounting state is missing.")
        engine = self.optimizer_strategy.privacy_engine
        if engine is None:
            engine = PrivacyEngine(accountant="rdp", secure_mode=False)
            self.optimizer_strategy.privacy_engine = engine
        # Use Opacus' supported decoder, including its mechanism check.
        engine.accountant.load_state_dict(copy.deepcopy(state))

    def on_client_id_changed(self, context: TrainingContext) -> None:
        if self.optimizer_strategy.privacy_engine is not None:
            self._client_states[self._client_id] = self.get_worker_state(context)
        self.optimizer_strategy.privacy_engine = None
        self._client_id = context.client_id
        context.state.pop("privacy_engine_metadata", None)
        if context.client_id in self._client_states:
            self.load_worker_state(self._client_states[context.client_id], context)


class DPTrainingStepStrategy(TrainingStepStrategy):
    """
    Training step strategy for differential privacy.

    Uses BatchMemoryManager to handle memory-efficient batching with DP.
    """

    def training_step(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        examples: torch.Tensor,
        labels: torch.Tensor,
        loss_criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        context: TrainingContext,
    ) -> torch.Tensor:
        """
        Perform one DP training step.

        Note: This is called within BatchMemoryManager context,
        so it follows standard training step pattern.

        Args:
            model: The model to train
            optimizer: The DP-wrapped optimizer
            examples: Input batch
            labels: Target labels
            loss_criterion: Loss computation function
            context: Training context

        Returns:
            Loss value for this step
        """
        if not isinstance(optimizer, DPOptimizer):
            raise TypeError("DP training requires an Opacus DPOptimizer")
        optimizer.zero_grad(set_to_none=True)

        outputs = model(examples)
        loss = loss_criterion(outputs, labels)

        # Check if create_graph is needed
        config = context.config
        if config.get("create_graph", False):
            loss.backward(create_graph=True)
        else:
            loss.backward()

        optimizer.step()
        # BatchMemoryManager still clips/accumulates each physical batch, but
        # only the last part of a logical batch updates weights/accounting.
        context.state["optimizer_step_completed"] = not optimizer._is_last_step_skipped

        return loss


class Trainer(ComposableTrainer):
    """
    A differentially private federated learning trainer using composable architecture.

    This trainer uses the ComposableTrainer with custom strategies and callbacks
    to implement differential privacy without inheritance.
    """

    def __init__(self, model=None, callbacks=None):
        """
        Initialize DP trainer with custom strategies and callbacks.

        Args:
            model: The model to train (class or instance)
            callbacks: Additional callback classes or instances
        """
        # Get DP configuration with safe defaults
        try:
            max_physical_batch_size = (
                Config().trainer.max_physical_batch_size
                if hasattr(Config().trainer, "max_physical_batch_size")
                else 128
            )
        except (ValueError, AttributeError):
            # Config not initialized or trainer not in config
            max_physical_batch_size = 128

        # Create DP-specific strategies
        dp_data_loader_strategy = DPDataLoaderStrategy()
        dp_optimizer_strategy = DPOptimizerStrategy(
            max_physical_batch_size=max_physical_batch_size
        )
        dp_training_step_strategy = DPTrainingStepStrategy()

        # Create DP callback
        dp_callback = DifferentialPrivacyCallback()

        # Combine with user callbacks
        callbacks_with_dp = [dp_callback]
        if callbacks is not None:
            callbacks_with_dp.extend(callbacks)

        # Initialize with DP strategies
        super().__init__(
            model=model,
            callbacks=callbacks_with_dp,
            loss_strategy=None,  # Uses DefaultLossCriterionStrategy
            optimizer_strategy=dp_optimizer_strategy,
            training_step_strategy=dp_training_step_strategy,
            lr_scheduler_strategy=None,  # Uses DefaultLRSchedulerStrategy
            model_update_strategy=DPAccountingStateStrategy(dp_optimizer_strategy),
            data_loader_strategy=dp_data_loader_strategy,
        )

        # Make model compatible with differential privacy
        self.make_model_private()

    def make_model_private(self):
        """Make the model private for use with the differential privacy engine."""
        model = self._require_model()
        errors = ModuleValidator.validate(model, strict=False)
        if len(errors) > 0:
            fixed_model = ModuleValidator.fix(model)
            self.model = fixed_model
            self.context.model = fixed_model
            errors = ModuleValidator.validate(fixed_model, strict=False)
            assert len(errors) == 0
            logging.info("Model validated and fixed for differential privacy.")

    def save_model(self, filename=None, location=None):
        """Snapshot plain model keys without removing live Opacus hooks."""
        model = self._require_model()
        if not isinstance(model, GradSampleModule) or self.model_state_dict is not None:
            return super().save_model(filename, location)

        previous_state = self.model_state_dict
        try:
            self.model_state_dict = model.get_submodule("_module").state_dict()
            return super().save_model(filename, location)
        finally:
            self.model_state_dict = previous_state

    def train_model(self, config, trainset, sampler, **kwargs):
        """Train one round with run-wide noise calibration and reusable hooks."""
        try:
            return self._train_model_private(config, trainset, sampler, **kwargs)
        finally:
            if isinstance(self.context.model, GradSampleModule):
                self.model = self.context.model.to_standard_module()
            elif isinstance(self.model, GradSampleModule):
                self.model = self.model.to_standard_module()
            self.context.model = self.model
            self.model_state_dict = None
            self._require_model().zero_grad(set_to_none=True)
            self.context.state["optimizer_step_completed"] = False

    def _train_model_private(self, config, trainset, sampler, **kwargs):
        """
        Training loop with BatchMemoryManager for differential privacy.

        This override is needed to wrap the training loop with BatchMemoryManager,
        which is required for memory-efficient DP training.
        """
        batch_size = config["batch_size"]
        self.trainset = trainset
        self.sampler = sampler
        self.context.config = config
        self.context.current_round = self.current_round

        # Reset tracking
        self.run_history.reset()
        self._loss_tracker.reset()

        # Callbacks: train run start (wraps model with GradSampleModule)
        self.callback_handler.call_event("on_train_run_start", self, config)

        # Strategy hook: on_train_start
        self.model_update_strategy.on_train_start(self.context)
        self.loss_strategy.on_train_start(self.context)

        # Create data loader using strategy (creates Subset)
        self.train_loader = self.data_loader_strategy.create_train_loader(
            trainset, sampler, batch_size, self.context
        )

        # Store train_loader in context
        self.context.state["train_loader"] = self.train_loader
        sampled_size = 0

        if sampler is not None and hasattr(sampler, "num_samples"):
            try:
                sampled_size = sampler.num_samples()
            except TypeError:
                sampled_size = 0

        if sampled_size == 0 and self.train_loader is not None:
            loader_sampler = getattr(self.train_loader, "sampler", None)
            if loader_sampler is not None and hasattr(loader_sampler, "__len__"):
                try:
                    sampled_size = len(loader_sampler)
                except TypeError:
                    sampled_size = 0

        if sampled_size == 0 and trainset is not None and hasattr(trainset, "__len__"):
            try:
                sampled_size = len(trainset)
            except TypeError:
                sampled_size = 0

        self.context.state["num_samples"] = sampled_size

        # Create optimizer using strategy (wraps with PrivacyEngine)
        # This also updates train_loader with poisson sampling
        model = self._require_model()
        self.optimizer = self.optimizer_strategy.create_optimizer(model, self.context)

        # Get the updated train loader with poisson sampling
        train_loader = self.context.state["train_loader"]
        max_physical_batch_size = self.context.state["max_physical_batch_size"]

        # Update model reference (it's now wrapped by privacy engine)
        if not isinstance(self.context.model, nn.Module):
            raise RuntimeError(
                "Differential privacy optimizer did not return a valid model instance."
            )
        self.model = self.context.model
        model = self.context.model

        # Create LR scheduler using strategy
        self.lr_scheduler = create_scheduler(
            self.lr_scheduler_strategy, self.optimizer, self.context
        )

        # Move model to device
        model.to(self.device)
        model.train()

        # Training epochs
        total_epochs = config["epochs"]
        tic = time.perf_counter()

        for self.current_epoch in range(1, total_epochs + 1):
            self.context.current_epoch = self.current_epoch

            # Wrap with BatchMemoryManager for DP
            if not isinstance(self.optimizer, DPOptimizer):
                raise RuntimeError(
                    "Differential privacy training requires a DPOptimizer instance."
                )
            with BatchMemoryManager(
                data_loader=train_loader,
                max_physical_batch_size=max_physical_batch_size,
                optimizer=self.optimizer,
            ) as memory_safe_train_loader:
                self._loss_tracker.reset()

                # Callbacks: epoch start
                self.callback_handler.call_event("on_train_epoch_start", self, config)

                # Training steps
                for batch_id, (examples, labels) in enumerate(memory_safe_train_loader):
                    # Store current batch in context
                    self.context.state["current_batch"] = batch_id

                    # Callbacks: step start
                    self.callback_handler.call_event(
                        "on_train_step_start", self, config, batch=batch_id
                    )

                    # Strategy hook: before_step
                    self.model_update_strategy.before_step(self.context)

                    # Move data to device
                    examples = examples.to(self.device)
                    labels = labels.to(self.device)

                    # Create loss criterion callable
                    def compute_loss(outputs, labels_inner):
                        return self.loss_strategy.compute_loss(
                            outputs, labels_inner, self.context
                        )

                    # Perform training step using strategy
                    loss = self.training_step_strategy.training_step(
                        model=model,
                        optimizer=self.optimizer,
                        examples=examples,
                        labels=labels,
                        loss_criterion=compute_loss,
                        context=self.context,
                    )

                    # Track loss
                    self._loss_tracker.update(loss, labels.size(0))

                    # Store last loss in context
                    self.context.state["last_loss"] = loss.item()

                    if self.context.state["optimizer_step_completed"]:
                        self.optimizer_strategy.on_optimizer_step(
                            self.optimizer, self.context
                        )
                        self.model_update_strategy.after_step(self.context)
                        self.callback_handler.call_event(
                            "on_train_step_end", self, config, batch=batch_id, loss=loss
                        )

            # LR scheduler step
            self.lr_scheduler_strategy.step(self.lr_scheduler, self.context)

            # Handle optimizer params state update if needed
            if hasattr(self.optimizer, "params_state_update"):
                update_fn = getattr(self.optimizer, "params_state_update")
                if callable(update_fn):
                    update_fn()

            # Simulate client's speed
            if (
                self.client_id != 0
                and hasattr(Config().clients, "speed_simulation")
                and Config().clients.speed_simulation
            ):
                self.simulate_sleep_time()

            # Save model for asynchronous mode
            if (
                hasattr(Config().server, "request_update")
                and Config().server.request_update
            ):
                model.cpu()
                training_time = time.perf_counter() - tic
                filename = checkpoint_name(
                    self.client_id, self.current_epoch, str(training_time),
                    suffix=".safetensors",
                )
                self.save_model(filename)
                model.to(self.device)

            # Update metrics
            self.run_history.update_metric("train_loss", self._loss_tracker.average)

            # Callbacks: epoch end
            self.callback_handler.call_event("on_train_epoch_end", self, config)

        # Strategy hook: on_train_end
        self.model_update_strategy.on_train_end(self.context)

        # Callbacks: train run end (cleans up GradSampleModule wrapper)
        self.callback_handler.call_event("on_train_run_end", self, config)
