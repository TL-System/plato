"""
Learning rate scheduler strategy implementations.

This module provides default and common LR scheduler strategies for
the composable trainer architecture.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

import torch
from torch.optim.lr_scheduler import LRScheduler

from plato.trainers import lr_schedulers as lr_scheduler_registry
from plato.trainers.strategies.base import LRSchedulerStrategy, TrainingContext

if TYPE_CHECKING:
    from timm.scheduler.scheduler import Scheduler as TimmScheduler


def _is_timm(scheduler: Any, *, plateau: bool = False) -> TypeGuard[TimmScheduler]:
    """Recognize timm schedulers, including subclasses provided by a user."""
    if "timm.scheduler" not in sys.modules:
        return False
    from timm.scheduler import PlateauLRScheduler
    from timm.scheduler.scheduler import Scheduler

    return isinstance(scheduler, PlateauLRScheduler if plateau else Scheduler)


def _past_epochs(context: TrainingContext) -> int:
    """Return the epochs, or optimizer steps, scheduled before this round."""
    if (
        not context.config.get("global_lr_scheduler")
        or context.current_round > context.config["rounds"]
    ):
        return 0
    return max(context.current_round - 1, 0) * lr_scheduler_registry.round_length(
        context.config
    )


def _latest_loss(context: TrainingContext) -> Any:
    """Return the mean loss of a finished epoch, else the loss of the last step.

    Private training provides no epoch loss, because it is private data.
    """
    return context.state.get("epoch_loss", context.state.get("last_loss"))


def create_scheduler(
    strategy: LRSchedulerStrategy,
    optimizer: torch.optim.Optimizer,
    context: TrainingContext,
    *,
    private: bool = False,
) -> Any:
    """Position a fresh optimizer at the start of this communication round."""
    scheduler = strategy.create_scheduler(optimizer, context)
    offset = _past_epochs(context)
    # Warmup returns a LinearLR and keeps the next schedule for later epochs.
    after_warmup, owner = scheduler, strategy
    while isinstance(owner, WarmupSchedulerStrategy):
        after_warmup, owner = owner._base_scheduler_obj, owner.base_scheduler
    if isinstance(after_warmup, torch.optim.lr_scheduler.ReduceLROnPlateau) or _is_timm(
        after_warmup, plateau=True
    ):
        if private:
            raise ValueError(
                "Plateau schedules use raw loss and cannot be used in private training."
            )
        if context.config.get("global_lr_scheduler"):
            raise ValueError(
                "Plateau schedules need metric history and cannot use "
                "global_lr_scheduler."
            )
        return scheduler
    if _is_timm(scheduler):
        scheduler.step(offset)
        return scheduler
    if not context.config.get("global_lr_scheduler"):
        return scheduler
    if not isinstance(scheduler, LRScheduler):
        raise ValueError("global_lr_scheduler requires an epoch-based scheduler.")
    if offset:
        # The optimizer is new, but these epochs have already been trained.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Detected call of .*lr_scheduler.step"
            )
            warnings.filterwarnings(
                "ignore", message="The epoch parameter in .*scheduler.step"
            )
            if isinstance(
                scheduler,
                (
                    torch.optim.lr_scheduler.SequentialLR,
                    torch.optim.lr_scheduler.ChainedScheduler,
                ),
            ) or isinstance(strategy, WarmupSchedulerStrategy):
                # Composite schedules keep state beyond the epoch index.
                for _ in range(offset):
                    strategy.step(scheduler, context)
            else:
                scheduler.step(offset)
    return scheduler


class DefaultLRSchedulerStrategy(LRSchedulerStrategy):
    """Call scheduler_fn(optimizer) or use the configured schedule, if any."""

    def __init__(
        self,
        scheduler_fn: Callable[[torch.optim.Optimizer], LRScheduler] | None = None,
    ) -> None:
        self.scheduler_fn = scheduler_fn

    def create_scheduler(
        self, optimizer: torch.optim.Optimizer, context: TrainingContext
    ) -> LRScheduler | None:
        """Create scheduler using registry or custom function."""
        if self.scheduler_fn is not None:
            return self.scheduler_fn(optimizer)
        if "lr_scheduler" not in context.config:
            return None
        return lr_scheduler_registry.get(
            optimizer,
            lr_scheduler=context.config["lr_scheduler"],
            trainer_config=context.config,
        )

    def step(self, scheduler: LRScheduler | None, context: TrainingContext) -> None:
        """Advance once after a completed epoch or optimizer step."""
        if _is_timm(scheduler):
            in_steps = context.config.get("local_steps_per_round")
            scheduler.step(
                _past_epochs(context)
                + (
                    context.state["local_optimizer_steps"]
                    if in_steps
                    else context.current_epoch
                ),
                metric=_latest_loss(context),
            )
        elif isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(_latest_loss(context))
        else:
            super().step(scheduler, context)


class NoSchedulerStrategy(LRSchedulerStrategy):
    """
    No learning rate scheduling - keeps LR constant.

    Example:
        >>> strategy = NoSchedulerStrategy()
        >>> trainer = ComposableTrainer(lr_scheduler_strategy=strategy)
    """

    def create_scheduler(
        self, optimizer: torch.optim.Optimizer, context: TrainingContext
    ) -> LRScheduler | None:
        """Return None for no scheduling."""
        return None


class CosineAnnealingLRSchedulerStrategy(LRSchedulerStrategy):
    """
    Cosine annealing learning rate scheduler.

    Args:
        T_max: Maximum number of epochs
        eta_min: Minimum learning rate
        last_epoch: The index of last epoch

    Example:
        >>> strategy = CosineAnnealingLRSchedulerStrategy(T_max=50)
        >>> trainer = ComposableTrainer(lr_scheduler_strategy=strategy)
    """

    def __init__(self, T_max: int, eta_min: float = 0.0, last_epoch: int = -1):
        """Initialize cosine annealing LR scheduler parameters."""
        self.T_max = T_max
        self.eta_min = eta_min
        self.last_epoch = last_epoch

    def create_scheduler(
        self, optimizer: torch.optim.Optimizer, context: TrainingContext
    ) -> LRScheduler:
        """Create cosine annealing LR scheduler."""
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.T_max,
            eta_min=self.eta_min,
            last_epoch=self.last_epoch,
        )


class ReduceLROnPlateauSchedulerStrategy(DefaultLRSchedulerStrategy):
    """
    Reduce learning rate when a metric has stopped improving.

    The metric is the training loss of each epoch, or of each optimizer step with
    `trainer.local_steps_per_round`.

    Args:
        mode: 'min' or 'max' - whether lower or higher metric is better
        factor: Factor by which to reduce learning rate
        patience: Number of epochs with no improvement to wait
        threshold: Threshold for measuring new optimum
        threshold_mode: 'rel' or 'abs'
        cooldown: Number of epochs to wait before resuming normal operation
        min_lr: Minimum learning rate
        eps: Minimal decay applied to lr

    Example:
        >>> strategy = ReduceLROnPlateauSchedulerStrategy(
        ...     mode='min',
        ...     factor=0.1,
        ...     patience=10
        ... )
        >>> trainer = ComposableTrainer(lr_scheduler_strategy=strategy)
    """

    def __init__(
        self,
        mode: Literal["min", "max"] = "min",
        factor: float = 0.1,
        patience: int = 10,
        threshold: float = 1e-4,
        threshold_mode: Literal["rel", "abs"] = "rel",
        cooldown: int = 0,
        min_lr: float = 0.0,
        eps: float = 1e-8,
    ):
        """Initialize reduce on plateau scheduler parameters."""
        self.mode: Literal["min", "max"] = mode
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.threshold_mode: Literal["rel", "abs"] = threshold_mode
        self.cooldown = cooldown
        self.min_lr = min_lr
        self.eps = eps

    def create_scheduler(
        self, optimizer: torch.optim.Optimizer, context: TrainingContext
    ) -> LRScheduler:
        """Create reduce on plateau scheduler."""
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=self.mode,
            factor=self.factor,
            patience=self.patience,
            threshold=self.threshold,
            threshold_mode=self.threshold_mode,
            cooldown=self.cooldown,
            min_lr=self.min_lr,
            eps=self.eps,
        )


class WarmupSchedulerStrategy(LRSchedulerStrategy):
    """
    Learning rate warmup followed by another scheduler.

    Args:
        warmup_epochs: Number of epochs for warmup
        warmup_start_lr: Starting learning rate for warmup
        base_scheduler: The scheduler to use after warmup

    Example:
        >>> base = CosineAnnealingLRSchedulerStrategy(T_max=50)
        >>> strategy = WarmupSchedulerStrategy(
        ...     warmup_epochs=5,
        ...     warmup_start_lr=0.0001,
        ...     base_scheduler=base
        ... )
        >>> trainer = ComposableTrainer(lr_scheduler_strategy=strategy)
    """

    def __init__(
        self,
        warmup_epochs: int,
        warmup_start_lr: float,
        base_scheduler: LRSchedulerStrategy | None = None,
    ):
        """Initialize warmup scheduler parameters."""
        self.warmup_epochs = warmup_epochs
        self.warmup_start_lr = warmup_start_lr
        self.base_scheduler = base_scheduler
        self._warmup_scheduler = None
        self._base_scheduler_obj = None
        self._current_epoch = 0

    def setup(self, context: TrainingContext) -> None:
        """Setup base scheduler if provided."""
        if self.base_scheduler is not None:
            self.base_scheduler.setup(context)

    def create_scheduler(
        self, optimizer: torch.optim.Optimizer, context: TrainingContext
    ) -> LRScheduler | None:
        """
        Create warmup scheduler.

        Note: This returns the warmup scheduler, but tracks the base scheduler internally.
        """
        # Get initial LR from optimizer
        initial_lr = optimizer.param_groups[0]["lr"]

        # Calculate warmup factor
        start_factor = self.warmup_start_lr / initial_lr if initial_lr > 0 else 1.0

        # Create warmup scheduler
        self._warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=start_factor,
            end_factor=1.0,
            total_iters=self.warmup_epochs,
        )

        # Create base scheduler if provided
        if self.base_scheduler is not None:
            self._base_scheduler_obj = self.base_scheduler.create_scheduler(
                optimizer, context
            )

        self._current_epoch = 0
        return self._warmup_scheduler

    def step(
        self,
        scheduler: LRScheduler | None,
        context: TrainingContext,
    ) -> None:
        """Step the appropriate scheduler based on current epoch."""
        self._current_epoch += 1

        if self._current_epoch <= self.warmup_epochs:
            # During warmup
            if self._warmup_scheduler is not None:
                self._warmup_scheduler.step()
        else:
            # After warmup, use base scheduler
            if self._base_scheduler_obj is not None:
                if self.base_scheduler is not None:
                    self.base_scheduler.step(self._base_scheduler_obj, context)
                else:
                    self._base_scheduler_obj.step()

    def teardown(self, context: TrainingContext) -> None:
        """Teardown base scheduler if provided."""
        if self.base_scheduler is not None:
            self.base_scheduler.teardown(context)


class TimmLRSchedulerStrategy(DefaultLRSchedulerStrategy):
    """Use the shared epoch schedule and track timm optimizer callbacks."""

    def create_scheduler(
        self, optimizer: torch.optim.Optimizer, context: TrainingContext
    ) -> LRScheduler | None:
        """Count completed updates independently of the epoch schedule."""
        updates = (
            1
            if context.config.get("local_steps_per_round")
            else context.state.get("optimizer_updates_per_epoch", 0)
        )
        self.num_updates = _past_epochs(context) * updates
        return super().create_scheduler(optimizer, context)

    def on_epoch_start(self, scheduler, context: TrainingContext) -> None:
        """Keep the actual optimizer update count across epoch boundaries."""

    def on_step(self, scheduler, context: TrainingContext) -> None:
        """Notify timm of optimizer updates. Epoch schedules retain their rate."""
        self.num_updates += 1
        if _is_timm(scheduler):
            scheduler.step_update(num_updates=self.num_updates)
