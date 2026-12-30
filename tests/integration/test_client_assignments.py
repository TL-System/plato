"""One process plays several clients. Every hook sees the one that it plays now."""

import asyncio
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from plato import client as client_launcher
from plato.callbacks.client import ClientCallback
from plato.clients import simple
from plato.clients.strategies import DefaultLifecycleStrategy
from plato.config import Config
from plato.samplers import registry as samplers
from plato.serialization.safetensor import serialize_tree
from tests.integration.utils import build_minimal_config, configure_environment
from tests.test_utils.fakes import FakeDatasource


@pytest.fixture(params=[True, False], ids=["simulated", "socket"])
def simulated(request, tmp_path):
    config = build_minimal_config(rounds=9)
    config["clients"]["comm_simulation"] = request.param
    config["server"]["request_update"] = True
    with configure_environment(config, runtime_root=tmp_path):
        yield request.param


def start(client_class=simple.Client, **parts):
    """Create a client as `server.run` does."""
    client = client_class(
        model=lambda: torch.nn.Linear(4, 2), datasource=FakeDatasource, **parts
    )
    client_launcher._prepare_client(client)
    return client


def play(client, client_id, current_round, session_id="run"):
    """Bring a server's message and payload to the client, which trains and answers."""
    weights = {"weight": torch.ones(2, 4) * client_id, "bias": torch.zeros(2)}
    payload = serialize_tree(weights)
    response = {
        "id": client_id,
        "current_round": current_round,
        "current_global_round": 10 * current_round,
        "session_id": session_id,
    }
    client.sio = SimpleNamespace(sid="a", emit=AsyncMock())

    async def exchange():
        core = client._composable
        if client.comm_simulation:
            path = f"{Config().params['checkpoint_path']}/to_client.pkl"
            with open(path, "wb") as file:
                pickle.dump(payload, file)
            await core.on_payload_to_arrive({**response, "payload_filename": path})
        else:
            await core.on_payload_to_arrive(response)
            await core.on_chunk(pickle.dumps(payload))
            await core.on_payload_arrived(client_id)
            await core.on_payload_done(client_id)

    asyncio.run(exchange())


def test_every_hook_sees_the_client_and_its_round(simulated):
    seen = []

    def look(where, client):
        trainer = client.trainer
        numbers = {client.client_id, trainer.client_id, client.algorithm.client_id}
        rounds = {client.current_round, trainer.current_round}
        global_rounds = {client.current_global_round, trainer.current_global_round}
        seen.append((where, numbers, rounds, global_rounds))

    class Lifecycle(DefaultLifecycleStrategy):
        def process_server_response(self, context, server_response):
            look("response", context)

        def configure(self, context):
            super().configure(context)
            look("configure", context)

    class Client(simple.Client):
        def inbound_received(self, inbound_processor):
            look("inbound", self)

        def outbound_ready(self, report, outbound_processor):
            look("outbound", self)

    class Callback(ClientCallback):
        def on_outbound_ready(self, client, report, outbound_processor):
            look("callback", client)

    client = start(Client, callbacks=[Callback], lifecycle_strategy=Lifecycle())
    steps = ["response", "configure", "inbound", "outbound", "callback"]
    for client_id, current_round in [(1, 1), (2, 2), (2, 3), (1, 4)]:
        seen.clear()
        play(client, client_id, current_round)
        # The first assignment also creates the trainer, before the response hook.
        first = ["configure"] if current_round == 1 else []
        assert seen == [
            (step, {client_id}, {current_round}, {10 * current_round})
            for step in first + steps
        ]


def test_outbound_hook_finds_the_report_and_the_data_of_its_client(simulated):
    seen = []

    class Client(simple.Client):
        def outbound_ready(self, report, outbound_processor):
            partition = samplers.get(self.datasource, self.client_id)
            seen.append((self.client_id, report.client_id))
            assert self.latest_report is report
            assert self.sampler.subset_indices == partition.subset_indices

    client = start(Client)
    play(client, 1, 1)
    play(client, 2, 2)
    assert seen == [(1, 1), (2, 2)]


def test_early_answer_leaves_the_playing_client_alone(simulated):
    answering = []

    class Client(simple.Client):
        def outbound_ready(self, report, outbound_processor):
            answering.append((self.client_id, self.current_round))
            assert self.latest_report is report and report.client_id == self.client_id
            self.note = report

    client = start(Client)
    play(client, 1, 1)
    play(client, 2, 2)
    before, trainer = dict(vars(client)), dict(vars(client.trainer))
    asyncio.run(client._composable.on_request_update({"client_id": 1, "time": 1e6}))
    assert answering == [(1, 1), (2, 2), (1, 1)]
    for part, kept in ((client, before), (client.trainer, trainer)):
        assert vars(part).keys() == kept.keys()
        assert all(value is kept[name] for name, value in vars(part).items())


def test_strategies_are_set_up_once_in_each_run(simulated):
    runs = []

    class Lifecycle(DefaultLifecycleStrategy):
        def setup(self, context):
            runs.append(context.client_id)

    client = start(lifecycle_strategy=Lifecycle())
    # A new run starts with the client that the server assigns.
    for session_id, client_id in [("a", 1), ("a", 2), ("b", 1), ("b", 2)]:
        play(client, client_id, 1, session_id)
    assert len(runs) == 2 and runs[1] == 1
