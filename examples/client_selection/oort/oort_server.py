"""
A federated learning server using Oort.

Reference:

F. Lai, X. Zhu, H. V. Madhyastha and M. Chowdhury, "Oort: Efficient Federated Learning via
Guided Participant Selection," in USENIX Symposium on Operating Systems Design and Implementation
(OSDI 2021), July 2021.
"""

import json

from oort_selection_strategy import OortSelectionStrategy

from plato.config import Config
from plato.servers import fedavg

# The attributes of the selection strategy that change during a run.
SELECTION_STATE = (
    "client_utilities",
    "client_durations",
    "client_last_rounds",
    "client_selected_times",
    "explored_clients",
    "unexplored_clients",
    "util_history",
    "desired_duration",
)


def _restore_client_ids(values: dict) -> dict:
    """Turn the keys that are client IDs or rounds back into numbers."""
    return {int(key) if key.isdigit() else key: values[key] for key in values}


class Server(fedavg.Server):
    """A federated learning server using the Oort client selection strategy."""

    def __init__(
        self, model=None, datasource=None, algorithm=None, trainer=None, callbacks=None
    ):
        server_config = Config().server

        strategy = OortSelectionStrategy(
            exploration_factor=server_config.exploration_factor,
            desired_duration=server_config.desired_duration,
            step_window=server_config.step_window,
            penalty=server_config.penalty,
            cut_off=getattr(server_config, "cut_off", 0.95),
            blacklist_num=getattr(server_config, "blacklist_num", 10),
        )

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            client_selection_strategy=strategy,
        )

    def save_extra(self, round_number: int) -> None:
        """Save what the selection has learned about the clients."""
        strategy = self.client_selection_strategy
        state = {name: getattr(strategy, name) for name in SELECTION_STATE}
        path = self.extra_path(round_number, "oort.json")
        path.write_text(json.dumps(state))

    def load_extra(self, round_number: int) -> None:
        """Go on with that knowledge."""
        strategy = self.client_selection_strategy
        path = self.extra_path(round_number, "oort.json")
        state = json.loads(path.read_text(), object_hook=_restore_client_ids)
        for name in SELECTION_STATE:
            setattr(strategy, name, state[name])
