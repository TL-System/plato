"""
Optimizer strategy implementations.

This module provides default and common optimizer strategies for
the composable trainer architecture.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from plato.config import Config
from plato.trainers import optimizers as optimizer_registry
from plato.trainers.strategies.base import OptimizerStrategy, TrainingContext
from plato.trainers.strategies.training_step import require_custom_step

OptimizerFactory = Callable[[nn.Module], torch.optim.Optimizer]
ParameterGroupsFn = Callable[[nn.Module], list[dict[str, Any]]]
OptimizerClass = type[torch.optim.Optimizer]


def _configured_lr() -> float:
    """Resolve the default rate for Adam and parameter groups."""
    config = Config()
    lr = getattr(config.trainer, "lr", None)
    if lr is None:
        params = getattr(config, "parameters", None)
        lr = getattr(getattr(params, "optimizer", None), "lr", None)
    if lr is None:
        raise ValueError("Set a learning rate, trainer.lr or parameters.optimizer.lr.")
    return float(lr)


class DefaultOptimizerStrategy(OptimizerStrategy):
    """Call optimizer_fn(model) at training start or use the configured optimizer."""

    def __init__(self, optimizer_fn: OptimizerFactory | None = None) -> None:
        self.optimizer_fn = optimizer_fn

    def setup(self, context: TrainingContext) -> None:
        if self.optimizer_fn is None and Config().trainer.get("optimizer") == "LBFGS":
            require_custom_step(context, "LBFGS")

    def create_optimizer(
        self, model: nn.Module, context: TrainingContext
    ) -> torch.optim.Optimizer:
        """Create an optimizer for the current model."""
        if self.optimizer_fn is None:
            return optimizer_registry.get(model)
        optimizer = self.optimizer_fn(model)
        if isinstance(optimizer, torch.optim.LBFGS):
            require_custom_step(context, "LBFGS")
        return optimizer


class AdamOptimizerStrategy(OptimizerStrategy):
    """
    Adam optimizer strategy.

    Args:
        lr: Learning rate (if None, uses config)
        betas: Coefficients for computing running averages
        eps: Term added to denominator for numerical stability
        weight_decay: Weight decay (L2 penalty)
        amsgrad: Whether to use AMSGrad variant

    Example:
        >>> strategy = AdamOptimizerStrategy(lr=0.001, betas=(0.9, 0.999))
        >>> trainer = ComposableTrainer(optimizer_strategy=strategy)
    """

    def __init__(
        self,
        lr: float | None = None,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ):
        """Initialize Adam optimizer parameters."""
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.amsgrad = amsgrad

    def setup(self, context: TrainingContext) -> None:
        """Get learning rate from config if not specified."""
        if self.lr is None:
            self.lr = _configured_lr()

    def create_optimizer(
        self, model: nn.Module, context: TrainingContext
    ) -> torch.optim.Optimizer:
        """Create Adam optimizer."""
        return torch.optim.Adam(
            model.parameters(),
            lr=self.lr if self.lr is not None else _configured_lr(),
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            amsgrad=self.amsgrad,
        )


class ParameterGroupOptimizerStrategy(OptimizerStrategy):
    """
    Optimizer strategy with custom parameter groups.

    This allows different learning rates or settings for different
    parts of the model (e.g., different rates for backbone vs head).

    Args:
        optimizer_class: Optimizer class to use (e.g., torch.optim.Adam)
        parameter_groups_fn: Function that takes model and returns list of param groups
        default_lr: Default learning rate (if None, uses config)
        optimizer_kwargs: Additional kwargs for optimizer

    Example:
        >>> def create_param_groups(model):
        ...     return [
        ...         {'params': model.backbone.parameters(), 'lr': 0.001},
        ...         {'params': model.head.parameters(), 'lr': 0.01}
        ...     ]
        >>> strategy = ParameterGroupOptimizerStrategy(
        ...     optimizer_class=torch.optim.Adam,
        ...     parameter_groups_fn=create_param_groups
        ... )
        >>> trainer = ComposableTrainer(optimizer_strategy=strategy)
    """

    def __init__(
        self,
        optimizer_class: OptimizerClass,
        parameter_groups_fn: ParameterGroupsFn,
        default_lr: float | None = None,
        **optimizer_kwargs,
    ):
        """Initialize parameter group optimizer strategy."""
        self.optimizer_class = optimizer_class
        self.parameter_groups_fn = parameter_groups_fn
        self.default_lr = default_lr
        self.optimizer_kwargs = optimizer_kwargs

    def setup(self, context: TrainingContext) -> None:
        """Get learning rate from config if not specified."""
        if issubclass(self.optimizer_class, torch.optim.LBFGS):
            require_custom_step(context, "LBFGS")
        if self.default_lr is None:
            self.default_lr = _configured_lr()

    def create_optimizer(
        self, model: nn.Module, context: TrainingContext
    ) -> torch.optim.Optimizer:
        """Create optimizer with custom parameter groups."""
        param_groups = self.parameter_groups_fn(model)

        for group in param_groups:
            group.setdefault("lr", self.default_lr)

        return self.optimizer_class(param_groups, **self.optimizer_kwargs)


class GradientClippingOptimizerStrategy(OptimizerStrategy):
    """
    Optimizer strategy wrapper that adds gradient clipping.

    This wraps another optimizer strategy and applies gradient clipping
    after each backward pass.

    Args:
        base_strategy: The underlying optimizer strategy
        max_norm: Max norm of gradients
        norm_type: Type of norm to use (2 for L2 norm)

    Example:
        >>> base = AdamOptimizerStrategy(lr=0.001)
        >>> strategy = GradientClippingOptimizerStrategy(
        ...     base_strategy=base,
        ...     max_norm=1.0
        ... )
        >>> trainer = ComposableTrainer(optimizer_strategy=strategy)
    """

    def __init__(
        self,
        base_strategy: OptimizerStrategy,
        max_norm: float = 1.0,
        norm_type: float = 2.0,
    ):
        """Initialize gradient clipping optimizer strategy."""
        self.base_strategy = base_strategy
        self.max_norm = max_norm
        self.norm_type = norm_type

    def setup(self, context: TrainingContext) -> None:
        """Setup base strategy."""
        self.base_strategy.setup(context)

    def create_optimizer(
        self, model: nn.Module, context: TrainingContext
    ) -> torch.optim.Optimizer:
        """Clip the accumulated gradient immediately before each actual update."""
        optimizer = self.base_strategy.create_optimizer(model, context)

        def clip_before_step(optimizer, args, kwargs):
            torch.nn.utils.clip_grad_norm_(
                [parameter for group in optimizer.param_groups
                 for parameter in group["params"]],
                max_norm=self.max_norm,
                norm_type=self.norm_type,
            )

        optimizer.register_step_pre_hook(clip_before_step)
        return optimizer

    def on_client_id_changed(self, context: TrainingContext) -> None:
        """Propagate ownership changes to the wrapped strategy."""
        self.base_strategy.on_client_id_changed(context)

    def on_optimizer_step(
        self, optimizer: torch.optim.Optimizer, context: TrainingContext
    ) -> None:
        """Forward the completed-update notification after the clipped step."""
        self.base_strategy.on_optimizer_step(optimizer, context)

    def teardown(self, context: TrainingContext) -> None:
        """Teardown base strategy."""
        self.base_strategy.teardown(context)
