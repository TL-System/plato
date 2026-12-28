"""
An implementation of the FedMos algorithm.

X. Wang, Y. Chen, Y. Li, X. Liao, H. Jin and B. Li, "FedMoS: Taming Client Drift in Federated Learning with Double Momentum and Adaptive Selection," IEEE INFOCOM 2023

Paper: https://ieeexplore.ieee.org/document/10228957

Source code: https://github.com/Distributed-Learning-Networking-Group/FedMoS
"""

from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.algorithms import (
    FedMosOptimizerStrategyFromConfig,
    FedMosStepStrategy,
    FedMosUpdateStrategy,
)


class Trainer(ComposableTrainer):
    """Estimate the local direction on one batch at two successive weights.

    The client takes a step along that direction, then interpolates toward
    the broadcast model. The config supplies algorithm.a and algorithm.mu.
    """

    def __init__(self, model=None, callbacks=None):
        """
        Initialize the FedMos trainer with composition-based strategies.

        Args:
            model: The neural network model to train
            callbacks: Optional list of callback handlers
        """
        super().__init__(
            model=model,
            callbacks=callbacks,
            optimizer_strategy=FedMosOptimizerStrategyFromConfig(),
            model_update_strategy=FedMosUpdateStrategy(),
            training_step_strategy=FedMosStepStrategy(),
        )
