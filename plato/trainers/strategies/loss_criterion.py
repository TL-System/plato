"""
Loss criterion strategy implementations.

This module provides default and common loss criterion strategies for
the composable trainer architecture.
"""

import torch
import torch.nn as nn

from plato.trainers import loss_criterion as loss_criterion_registry
from plato.trainers.strategies.base import LossCriterionStrategy, TrainingContext
from plato.trainers.strategies.training_step import LossFn, require_custom_step


class DefaultLossCriterionStrategy(LossCriterionStrategy):
    """Call loss_fn(outputs, labels) or use the configured loss."""

    def __init__(self, loss_fn: LossFn | None = None) -> None:
        self.loss_fn = loss_fn
        self._criterion: LossFn | None = None

    def setup(self, context: TrainingContext) -> None:
        """Resolve the loss before the trainer sets up its training step."""
        self._criterion = (
            loss_criterion_registry.get() if self.loss_fn is None else self.loss_fn
        )
        if isinstance(self._criterion, (nn.MarginRankingLoss, nn.TripletMarginLoss)):
            require_custom_step(context, type(self._criterion).__name__)

    def on_train_start(self, context: TrainingContext) -> None:
        """Keep negatives for one training, including when a worker is reused."""
        loss_criterion_registry.reset_memory_bank(self._criterion)

    def compute_loss(
        self, outputs: torch.Tensor, labels: torch.Tensor, context: TrainingContext
    ) -> torch.Tensor:
        """Compute the loss for one batch."""
        if self._criterion is None:
            raise RuntimeError("Call setup() before computing the loss.")
        return self._criterion(outputs, labels)


class CrossEntropyLossStrategy(DefaultLossCriterionStrategy):
    """Compute cross entropy with optional class weights and label smoothing."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.ignore_index = ignore_index

    def setup(self, context: TrainingContext) -> None:
        """Initialize the cross-entropy loss criterion."""
        self._criterion = nn.CrossEntropyLoss(
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )


class CompositeLossStrategy(LossCriterionStrategy):
    """
    Composite loss strategy that combines multiple loss strategies.

    This allows combining different loss functions with weights,
    useful for multi-task learning or regularization.

    Args:
        strategies: List of (strategy, weight) tuples

    Example:
        >>> base_loss = CrossEntropyLossStrategy()
        >>> reg_loss = L2RegularizationStrategy(weight=0.01)
        >>> composite = CompositeLossStrategy([
        ...     (base_loss, 1.0),
        ...     (reg_loss, 0.1)
        ... ])
        >>> trainer = ComposableTrainer(loss_strategy=composite)
    """

    def __init__(self, strategies: list):
        """
        Initialize composite loss.

        Args:
            strategies: List of (strategy, weight) tuples or just strategies
                       If just strategies, all weights default to 1.0
        """
        self.strategies = []
        for item in strategies:
            if isinstance(item, tuple):
                strategy, weight = item
                self.strategies.append((strategy, weight))
            else:
                self.strategies.append((item, 1.0))

    def setup(self, context: TrainingContext) -> None:
        """Setup all component strategies."""
        for strategy, _ in self.strategies:
            strategy.setup(context)

    def on_train_start(self, context: TrainingContext) -> None:
        """Refresh each component's received-model snapshot for this run."""
        for strategy, _ in self.strategies:
            strategy.on_train_start(context)

    def on_client_id_changed(self, context: TrainingContext) -> None:
        """Propagate logical-client ownership to each component."""
        for strategy, _ in self.strategies:
            strategy.on_client_id_changed(context)

    def compute_loss(
        self, outputs: torch.Tensor, labels: torch.Tensor, context: TrainingContext
    ) -> torch.Tensor:
        """Compute weighted sum of all losses."""
        total_loss = torch.tensor(0.0, device=outputs.device)

        for strategy, weight in self.strategies:
            loss = strategy.compute_loss(outputs, labels, context)
            total_loss = total_loss + weight * loss

        return total_loss

    def teardown(self, context: TrainingContext) -> None:
        """Teardown all component strategies."""
        for strategy, _ in self.strategies:
            strategy.teardown(context)


class L2RegularizationStrategy(LossCriterionStrategy):
    """
    L2 regularization (weight decay) as a loss term.

    This can be composed with other losses to add explicit L2 regularization.
    Note: Most optimizers have built-in weight_decay, which is often preferred.

    Args:
        weight: Regularization weight (lambda)

    Example:
        >>> strategy = CompositeLossStrategy([
        ...     (CrossEntropyLossStrategy(), 1.0),
        ...     (L2RegularizationStrategy(weight=0.01), 1.0)
        ... ])
    """

    def __init__(self, weight: float = 0.01):
        """Initialize L2 regularization parameters."""
        self.weight = weight

    def compute_loss(
        self, outputs: torch.Tensor, labels: torch.Tensor, context: TrainingContext
    ) -> torch.Tensor:
        """Compute L2 regularization term."""
        l2_loss = torch.tensor(0.0, device=outputs.device)

        model = context.model
        if model is None:
            raise ValueError(
                "Training context must provide a model for L2 regularization."
            )

        for param in model.parameters():
            l2_loss = l2_loss + torch.sum(param**2)

        return self.weight * l2_loss
