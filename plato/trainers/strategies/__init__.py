"""
Trainer strategies for composable architecture.

This package provides strategy interfaces and implementations for the
composable trainer design pattern. Strategies allow customizing different
aspects of training through composition instead of inheritance.

Strategy Types:
    - LossCriterionStrategy: Customize loss computation
    - OptimizerStrategy: Customize optimizer creation
    - TrainingStepStrategy: Customize training step logic
    - LRSchedulerStrategy: Customize learning rate scheduling
    - ModelUpdateStrategy: Manage state and model updates
    - DataLoaderStrategy: Customize data loading
    - TestingStrategy: Customize evaluation (in strategies.base)

Example:
    >>> from plato.trainers.composable import ComposableTrainer
    >>> from plato.trainers.strategies import (
    ...     CrossEntropyLossStrategy,
    ...     AdamOptimizerStrategy,
    ... )
    >>>
    >>> trainer = ComposableTrainer(
    ...     loss_strategy=CrossEntropyLossStrategy(),
    ...     optimizer_strategy=AdamOptimizerStrategy(lr=0.001)
    ... )
"""

# Base classes
from plato.trainers.strategies.base import (
    DataLoaderStrategy,
    LossCriterionStrategy,
    LRSchedulerStrategy,
    ModelUpdateStrategy,
    OptimizerStrategy,
    Strategy,
    TrainingContext,
    TrainingStepStrategy,
)

# Data loader strategies
from plato.trainers.strategies.data_loader import (
    CustomCollateFnDataLoaderStrategy,
    DefaultDataLoaderStrategy,
)

# Loss criterion strategies
from plato.trainers.strategies.loss_criterion import (
    CompositeLossStrategy,
    CrossEntropyLossStrategy,
    DefaultLossCriterionStrategy,
    L2RegularizationStrategy,
)

# LR scheduler strategies
from plato.trainers.strategies.lr_scheduler import (
    CosineAnnealingLRSchedulerStrategy,
    DefaultLRSchedulerStrategy,
    NoSchedulerStrategy,
    ReduceLROnPlateauSchedulerStrategy,
    TimmLRSchedulerStrategy,
    WarmupSchedulerStrategy,
)

# Model update strategies
from plato.trainers.strategies.model_update import (
    CompositeUpdateStrategy,
    NoOpUpdateStrategy,
    StateTrackingUpdateStrategy,
)

# Optimizer strategies
from plato.trainers.strategies.optimizer import (
    AdamOptimizerStrategy,
    DefaultOptimizerStrategy,
    GradientClippingOptimizerStrategy,
    ParameterGroupOptimizerStrategy,
)

# Training step strategies
from plato.trainers.strategies.training_step import (
    CustomBackwardStepStrategy,
    DefaultTrainingStepStrategy,
    GradientAccumulationStepStrategy,
    GradientClippingStepStrategy,
    MixedPrecisionStepStrategy,
    MultipleForwardPassStepStrategy,
    ValidateBeforeStepStrategy,
)

__all__ = [
    # Base
    "Strategy",
    "TrainingContext",
    "LossCriterionStrategy",
    "OptimizerStrategy",
    "TrainingStepStrategy",
    "LRSchedulerStrategy",
    "ModelUpdateStrategy",
    "DataLoaderStrategy",
    # Loss criterion
    "DefaultLossCriterionStrategy",
    "CrossEntropyLossStrategy",
    "CompositeLossStrategy",
    "L2RegularizationStrategy",
    # Optimizer
    "DefaultOptimizerStrategy",
    "AdamOptimizerStrategy",
    "ParameterGroupOptimizerStrategy",
    "GradientClippingOptimizerStrategy",
    # Training step
    "DefaultTrainingStepStrategy",
    "GradientAccumulationStepStrategy",
    "MixedPrecisionStepStrategy",
    "GradientClippingStepStrategy",
    "CustomBackwardStepStrategy",
    "MultipleForwardPassStepStrategy",
    "ValidateBeforeStepStrategy",
    # LR scheduler
    "DefaultLRSchedulerStrategy",
    "NoSchedulerStrategy",
    "CosineAnnealingLRSchedulerStrategy",
    "ReduceLROnPlateauSchedulerStrategy",
    "TimmLRSchedulerStrategy",
    "WarmupSchedulerStrategy",
    # Model update
    "NoOpUpdateStrategy",
    "StateTrackingUpdateStrategy",
    "CompositeUpdateStrategy",
    # Data loader
    "DefaultDataLoaderStrategy",
    "CustomCollateFnDataLoaderStrategy",
]
