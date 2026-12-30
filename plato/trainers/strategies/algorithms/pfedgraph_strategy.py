"""Client loss for pFedGraph (ICML 2023)."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from plato.config import Config
from plato.trainers import loss_criterion
from plato.trainers.strategies.base import LossCriterionStrategy, TrainingContext


def _trainable_vector(model: nn.Module | None) -> torch.Tensor:
    """Flatten trainable parameters into a single vector."""
    if model is None:
        raise ValueError("Training context must provide a model for pFedGraph.")
    params = [param.view(-1) for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError("No trainable parameters available for pFedGraph.")
    return torch.cat(params)


class PFedGraphLossStrategy(LossCriterionStrategy):
    """
    pFedGraph loss strategy with cosine similarity regularization.

    The objective follows Equation (3) in the paper by maximizing cosine
    similarity between the local model and the aggregated model.
    """

    def __init__(
        self,
        lambda_reg: float = 0.01,
        base_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        | None = None,
        eps: float = 1e-12,
    ):
        if lambda_reg < 0:
            raise ValueError("lambda_reg must be non-negative for pFedGraph.")

        self.lambda_reg = lambda_reg
        self.base_loss_fn = base_loss_fn
        self._reference: torch.Tensor | None = None
        self.eps = eps
        self._criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = (
            None
        )

    def setup(self, context: TrainingContext) -> None:
        if self.base_loss_fn is None:
            self._criterion = loss_criterion.get()
        else:
            self._criterion = self.base_loss_fn

    def on_client_id_changed(self, context: TrainingContext) -> None:
        self._reference = None

    def on_train_start(self, context: TrainingContext) -> None:
        """Keep the received model fixed for this training."""
        self._reference = None
        if self.lambda_reg:
            self._reference = _trainable_vector(context.model).detach().cpu()

    def compute_loss(
        self, outputs: torch.Tensor, labels: torch.Tensor, context: TrainingContext
    ) -> torch.Tensor:
        criterion = self._criterion
        if criterion is None:
            raise RuntimeError("pFedGraph loss criterion has not been initialised.")

        base_loss = criterion(outputs, labels)
        if self.lambda_reg == 0:
            return base_loss

        if self._reference is None:
            raise RuntimeError("pFedGraph needs a reference from on_train_start.")
        current = _trainable_vector(context.model)
        if self._reference.shape != current.shape:
            raise ValueError("The pFedGraph reference has a different size.")

        similarity = nn.functional.cosine_similarity(
            self._reference.to(current.device), current, dim=0, eps=self.eps
        )
        return base_loss - self.lambda_reg * similarity


class PFedGraphLossStrategyFromConfig(PFedGraphLossStrategy):
    """Config-driven variant of the pFedGraph loss strategy."""

    def __init__(self):
        algorithm = getattr(Config(), "algorithm", None)
        super().__init__(lambda_reg=getattr(algorithm, "pfedgraph_lambda", 0.01))
