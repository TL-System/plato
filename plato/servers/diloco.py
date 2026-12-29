"""A federated averaging server with DiLoCo's outer optimizer."""

import logging

from plato.config import Config
from plato.serialization.safetensor import deserialize_tree, serialize_tree
from plato.servers import fedavg
from plato.servers.strategies.aggregation import DiLoCoAggregationStrategy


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

    def save_extra(self, round_number: int) -> None:
        """Save the momentum of the outer optimizer."""
        path = self.extra_path(round_number, "diloco_momentum.safetensors")
        path.write_bytes(serialize_tree(self.outer.momentum))

    def load_extra(self, round_number: int) -> None:
        """Continue with the momentum of the restored round."""
        path = self.extra_path(round_number, "diloco_momentum.safetensors")
        self.outer.momentum = deserialize_tree(path.read_bytes())
