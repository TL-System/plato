"""
A self-supervised federated learning trainer with FedEMA.

This trainer uses the composable trainer architecture with custom callbacks
and loss strategy to implement FedEMA-specific functionality (dual loss computation
and momentum updates).
"""

from collections.abc import Callable

import torch
from fedema_callback import FedEMAState

from plato.callbacks.byol import BYOLMomentumCallback
from plato.config import Config
from plato.trainers import loss_criterion
from plato.trainers import self_supervised_learning as ssl_trainer
from plato.trainers.strategies.base import LossCriterionStrategy, TrainingContext


class FedEMALossCriterionStrategy(LossCriterionStrategy):
    """
    Loss criterion strategy for FedEMA with dual loss computation.

    FedEMA computes the loss as the average of two SSL losses when
    the model outputs are tuples/lists (dual views).
    """

    def __init__(self) -> None:
        """Initialize the FedEMA loss strategy."""
        self._ssl_criterion: Callable[..., torch.Tensor] | None = None
        self._personalization_criterion: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None

    def setup(self, context: TrainingContext) -> None:
        """Initialize loss criterion."""
        self._ssl_criterion = loss_criterion.get()

    def compute_loss(
        self, outputs: torch.Tensor, labels: torch.Tensor, context: TrainingContext
    ) -> torch.Tensor:
        """Compute FedEMA loss based on current training phase."""
        current_round = context.current_round

        # Personalization phase - use standard SSL loss
        if current_round > Config().trainer.rounds:
            if self._personalization_criterion is None:
                loss_criterion_type = Config().algorithm.personalization.loss_criterion
                loss_criterion_params = {}
                if hasattr(Config().parameters.personalization, "loss_criterion"):
                    loss_criterion_params = (
                        Config().parameters.personalization.loss_criterion._asdict()
                    )
                self._personalization_criterion = loss_criterion.get(
                    loss_criterion=loss_criterion_type,
                    loss_criterion_params=loss_criterion_params,
                )
            personalization_criterion = self._personalization_criterion
            if personalization_criterion is None:
                raise RuntimeError("Personalization loss criterion is unavailable.")
            return personalization_criterion(outputs, labels)

        # SSL training phase - use FedEMA dual loss
        else:
            criterion = self._ssl_criterion
            if criterion is None:
                raise RuntimeError("SSL loss criterion is unavailable.")
            if isinstance(outputs, (list, tuple)):
                # FedEMA: average of two losses
                loss = 0.5 * (criterion(*outputs[0]) + criterion(*outputs[1]))
                return loss
            else:
                return criterion(outputs)


class Trainer(ssl_trainer.Trainer):
    """
    A federated learning trainer using FedEMA algorithm.

    This trainer extends the SSL trainer with FedEMA-specific functionality
    via a custom callback and loss strategy. It uses the composable trainer
    architecture with callbacks for momentum updates and a custom loss strategy
    for dual loss computation.
    """

    def __init__(self, model=None, callbacks=None):
        """
        Initialize the FedEMA trainer with FedEMA callback and loss strategy.

        Arguments:
            model: The model to train (SSL model with momentum encoders)
            callbacks: List of callback classes or instances
        """
        super().__init__(
            model=model, callbacks=[BYOLMomentumCallback(), *(callbacks or [])]
        )

        self.model_update_strategy = FedEMAState(self.local_layers)

        # Replace the SSL loss strategy with FedEMA loss strategy
        self.loss_strategy = FedEMALossCriterionStrategy()
        self.loss_strategy.setup(self.context)
