"""
A personalized federated learning trainer using APFL.

Reference:
Deng, Y., Kamani, M. M., & Mahdavi, M. (2020).
"Adaptive Personalized Federated Learning."
arXiv preprint arXiv:2003.13461.

Paper: https://arxiv.org/abs/2003.13461
"""

import torch
from torch import nn

from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.algorithms import (
    APFLStepStrategy,
    APFLUpdateStrategyFromConfig,
)


class _MixedModel(nn.Module):
    """Predict with the same mixture of outputs used to train the client."""

    def __init__(self, shared: nn.Module, personal: nn.Module, alpha: float):
        super().__init__()
        self.shared = shared
        self.personal = personal
        self.alpha = alpha

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return (
            self.alpha * self.personal(inputs) + (1 - self.alpha) * self.shared(inputs)
        )


class Trainer(ComposableTrainer):
    """
    A trainer using the APFL algorithm with composition-based design.

    APFL (Adaptive Personalized Federated Learning) maintains two models:
    1. Global model (w): Received from server and updated via federated averaging
    2. Personalized model (v): Kept locally and optimized for client's data

    The key innovation is an adaptive mixing parameter α that determines the
    interpolation between the two models:
        output = α * v + (1 - α) * w

    The parameter α is learned adaptively for each client based on their local
    data, allowing clients to determine the optimal balance between personalization
    and global knowledge.

    The initial alpha value and learning rate are read from the configuration file.
    """

    def __init__(self, model=None, callbacks=None):
        """
        Initialize the APFL trainer with composition-based strategies.

        Args:
            model: The neural network model to train (used as global model template)
            callbacks: Optional list of callback handlers
        """
        super().__init__(
            model=model,
            callbacks=callbacks,
            model_update_strategy=APFLUpdateStrategyFromConfig(model_fn=None),
            training_step_strategy=APFLStepStrategy(),
        )

    def test_model(self, config, testset, sampler=None, **kwargs) -> float:
        """Evaluate the client's current mixture without changing shared weights."""
        shared = self._require_model()
        personal = self.context.state.get("apfl_personalized_model")
        if personal is not None:
            self.model = _MixedModel(shared, personal, self.context.state["apfl_alpha"])
        try:
            return super().test_model(config, testset, sampler, **kwargs)
        finally:
            self.model = shared
