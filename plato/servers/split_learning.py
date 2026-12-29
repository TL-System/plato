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

from plato.config import Config
from plato.datasources import registry as datasources_registry
from plato.samplers import all_inclusive
from plato.servers import fedavg
from plato.servers.strategies.aggregation import SplitLearningAggregationStrategy
from plato.servers.strategies.client_selection import (
    SplitLearningSequentialSelectionStrategy,
)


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

        # Set up the test set even when server.do_test is false
        if self.datasource is None and self.custom_datasource is None:
            self.datasource = datasources_registry.get(client_id=0)
        elif self.datasource is None and self.custom_datasource is not None:
            self.datasource = self.custom_datasource()
        datasource = self.require_datasource()
        self.testset = datasource.get_test_set()
        self.testset_sampler = all_inclusive.Sampler(datasource, testing=True)

    def customize_server_payload(self, payload):
        """Wrap up generating the server payload with any additional information."""
        trainer = self.require_trainer()
        if self.phase == "prompt":
            # Split learning server doesn't send weights to client
            return (None, "prompt")
        return (trainer.get_gradients(), "gradients")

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
        await self._test_global_model()
        self.next_client = True
        release = getattr(
            self.client_selection_strategy, "release_current_client", None
        )
        if callable(release):
            release(self.context)
