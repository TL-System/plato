"""
A federated learning server using split learning.

Reference:

Vepakomma, et al., "Split Learning for Health: Distributed Deep Learning without Sharing
Raw Patient Data," in Proc. AI for Social Good Workshop, affiliated with ICLR 2018.

https://arxiv.org/pdf/1812.00564.pdf

Chopra, Ayush, et al. "AdaSplit: Adaptive Trade-offs for Resource-constrained Distributed
Deep Learning." arXiv preprint arXiv:2112.01637 (2021).

https://arxiv.org/pdf/2112.01637.pdf
"""

import json

from plato.algorithms.split_learning import Algorithm
from plato.config import Config
from plato.servers import fedavg
from plato.servers.strategies.aggregation import SplitLearningAggregationStrategy
from plato.servers.strategies.client_selection import (
    SplitLearningSequentialSelectionStrategy,
)
from plato.trainers.split_learning import Trainer


# pylint:disable=too-many-instance-attributes
class Server(fedavg.Server):
    """The split learning server."""

    # pylint:disable=too-many-arguments
    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        client_selection_strategy=None,
    ):
        if client_selection_strategy is None:
            client_selection_strategy = SplitLearningSequentialSelectionStrategy()
        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            client_selection_strategy=client_selection_strategy,
            aggregation_strategy=SplitLearningAggregationStrategy(),
        )
        # Split learning clients interact with server sequentially
        assert Config().clients.per_round == 1
        self.phase = "prompt"
        self.next_client = True

    def require_trainer(self) -> Trainer:
        """Return the trainer that holds the gradients at the cut."""
        trainer = super().require_trainer()
        if not isinstance(trainer, Trainer):
            raise TypeError("Expected a plato.trainers.split_learning.Trainer.")
        return trainer

    def require_algorithm(self) -> Algorithm:
        """Return the algorithm that exchanges the client's layers."""
        algorithm = super().require_algorithm()
        if not isinstance(algorithm, Algorithm):
            raise TypeError("Expected a plato.algorithms.split_learning.Algorithm.")
        return algorithm

    def server_payload(self, client_id: int) -> tuple:
        """Start a turn or return the gradients for the last batch."""
        if self.phase == "prompt":
            return None, "prompt"
        return self.require_trainer().cut_layer_grad, "gradients"

    async def _client_disconnected(self, sid):
        """Give up the turn of a lost client: it may have used the last gradients."""
        if self.clients.get(sid) in self.selected_clients:
            self.phase = "prompt"
            self.next_client = True
        await super()._client_disconnected(sid)

    def save_to_checkpoint(self) -> None:
        """Save once per turn, and at the end so that `--resume` sees a finished run."""
        if self.phase == "prompt" or self.current_round >= self._last_round():
            super().save_to_checkpoint()

    def _client_queue(self) -> list[int]:
        """Return the clients that still have a turn before the next shuffle."""
        key = SplitLearningSequentialSelectionStrategy.STATE_KEY
        return self.context.state.setdefault(key, {}).setdefault("client_queue", [])

    def save_extra(self, round_number: int) -> None:
        """Save the order of the clients still to come."""
        path = self.extra_path(round_number, "client_queue.json")
        path.write_text(json.dumps(self._client_queue()))

    def load_extra(self, round_number: int) -> None:
        """Go on with that order instead of a new shuffle."""
        path = self.extra_path(round_number, "client_queue.json")
        self._client_queue()[:] = json.loads(path.read_text())

    async def _evaluate_model(self) -> None:
        """Test the assembled model once before scheduling another client."""
        if self.phase != "prompt":
            return
        await super()._evaluate_model()
        self.next_client = True
        release = getattr(
            self.client_selection_strategy, "release_current_client", None
        )
        if callable(release):
            release(self.context)
