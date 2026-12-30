"""
Testing strategies for model evaluation.

This module provides default and custom testing strategy implementations
for the composable trainer architecture.
"""

from typing import Any

import torch

from plato.samplers.sampler_utils import torch_sampler
from plato.trainers.strategies.base import TestingStrategy


def metric_for(trainer: Any) -> tuple[str, bool]:
    """A trainer without a testing strategy has the classification defaults."""
    strategy = getattr(trainer, "testing_strategy", None)
    return (
        getattr(strategy, "metric", TestingStrategy.metric),
        getattr(strategy, "higher_is_better", TestingStrategy.higher_is_better),
    )


def format_score(trainer: Any, score: float, *, target: bool = False) -> str:
    """Show a measured score or the condition that ends training."""
    metric, higher_is_better = metric_for(trainer)
    separator = ": "
    if target:
        separator = " >= " if higher_is_better else " <= "
    value = f"{score:.2%}" if metric == "accuracy" else f"{score:.2f}"
    return f"{metric}{separator}{value}"


class DefaultTestingStrategy(TestingStrategy):
    """
    Default testing strategy for standard classification tasks.

    Uses standard accuracy computation with argmax over logits.
    """

    def __init__(self):
        self.personalized_trainset = None

    def test_model(self, model, config, testset, sampler, context):
        """
        Test the model using standard classification accuracy.

        Args:
            model: The model to test
            config: Testing configuration dictionary
            testset: Test dataset
            sampler: Optional data sampler for test set
            context: Training context

        Returns:
            Classification accuracy as a float
        """
        model.to(context.device)
        model.eval()

        # Create test data loader
        batch_size = config.get("batch_size", 32)

        test_loader = torch.utils.data.DataLoader(
            testset,
            batch_size=batch_size,
            shuffle=False,
            sampler=torch_sampler(sampler),
        )

        correct = 0
        total = 0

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

        return correct / total if total > 0 else 0
