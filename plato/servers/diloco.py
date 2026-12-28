"""A federated averaging server with DiLoCo's outer optimizer."""

import logging

import torch

from plato.config import Config
from plato.servers import fedavg
from plato.servers.strategies.aggregation import DiLoCoAggregationStrategy
from plato.utils.checkpoint_paths import checkpoint_name, checkpoint_path


class Server(fedavg.Server):
    """Treat the clients' average change as a gradient for an outer optimizer."""

    def __init__(self, **kwargs):
        self._check_config()
        self.outer = DiLoCoAggregationStrategy(**getattr(Config().server, "diloco", {}))
        super().__init__(aggregation_strategy=self.outer, **kwargs)

    @staticmethod
    def _check_config() -> None:
        """Stop before training if DiLoCo's rounds cannot work as described."""
        config = Config()
        if getattr(config.trainer, "local_steps_per_round", None) is None:
            raise ValueError("DiLoCo requires trainer.local_steps_per_round.")
        if config.clients.per_round != config.clients.total_clients:
            raise ValueError(
                "DiLoCo trains every client in each round: clients.per_round must "
                "equal clients.total_clients."
            )
        if not getattr(config.server, "synchronous", True):
            raise ValueError("DiLoCo does not support asynchronous mode.")
        if not getattr(config.trainer, "preserve_optimizer_state", False):
            logging.warning(
                "DiLoCo clients keep their optimizer state between rounds. "
                "Set trainer.preserve_optimizer_state = true to follow the paper."
            )
        if hasattr(config.trainer, "lr_scheduler") and not getattr(
            config.trainer, "global_lr_scheduler", False
        ):
            logging.warning(
                "The learning-rate schedule starts again in every round. "
                "Set trainer.global_lr_scheduler = true to continue it."
            )

    def _momentum_path(self) -> str:
        """Locate the outer momentum next to the checkpoint of this round."""
        return checkpoint_path(
            Config.params["checkpoint_path"],
            checkpoint_name("diloco_momentum", self.current_round, suffix=".pth"),
        )

    def save_to_checkpoint(self) -> None:
        """Save the outer momentum before the round that a resumed run reads."""
        torch.save(self.outer.momentum, self._momentum_path())
        super().save_to_checkpoint()

    def _resume_from_checkpoint(self):
        """Continue with the outer momentum of the restored round."""
        super()._resume_from_checkpoint()
        self.outer.momentum = torch.load(self._momentum_path(), weights_only=True)
