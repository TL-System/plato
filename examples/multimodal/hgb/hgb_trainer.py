"""Training with a blended loss."""

import torch.nn.functional as F

from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.base import LossCriterionStrategy


class BlendedLossStrategy(LossCriterionStrategy):
    """Weigh the loss of each modality and of the fusion by z (line 17)."""

    def compute_loss(self, outputs, labels, context):
        z = context.state["z"]
        return sum(z[name] * F.cross_entropy(outputs[name], labels) for name in z)


class Trainer(ComposableTrainer):
    """The default trainer with the blended loss."""

    def __init__(self, model=None, callbacks=None):
        super().__init__(model, callbacks, loss_strategy=BlendedLossStrategy())
