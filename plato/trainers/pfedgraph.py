"""Composable trainer for pFedGraph."""

from __future__ import annotations

from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.algorithms.pfedgraph_strategy import (
    PFedGraphLossStrategyFromConfig,
)


class Trainer(ComposableTrainer):
    """Apply the pFedGraph loss to the received model."""

    def __init__(self, model=None, callbacks=None):
        super().__init__(
            model=model,
            callbacks=callbacks,
            loss_strategy=PFedGraphLossStrategyFromConfig(),
        )
