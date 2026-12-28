"""FedProx trainer with a squared L2 penalty on local model drift."""

from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.algorithms.fedprox_strategy import (
    FedProxLossStrategyFromConfig,
)


class Trainer(ComposableTrainer):
    """Apply the configured proximal loss with an ordinary optimizer."""

    def __init__(self, model=None, callbacks=None):
        super().__init__(
            model=model,
            callbacks=callbacks,
            loss_strategy=FedProxLossStrategyFromConfig(),
        )
