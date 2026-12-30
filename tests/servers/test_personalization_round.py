"""Every client takes part in the round after the regular ones."""

import asyncio
import csv
import logging
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch
from safetensors.torch import load_file

from plato.config import Config
from plato.servers.strategies.aggregation import FedAvgAggregationStrategy
from plato.trainers.composable import ComposableTrainer
from tests.integration.utils import build_minimal_config, configure_environment
from tests.servers.test_runtime_review_regressions import _complete, _report

EVERYONE = list(range(1, 11))
REAL_CLOCK = {
    "synchronous": False,
    "minimum_clients_aggregated": 1,
    "staleness_bound": 10,
}


@pytest.mark.parametrize("trainer", ["configured", "private", "basic"])
def test_private_training_has_no_budget_for_personalization(temp_config, trainer):
    pytest.importorskip("opacus", reason="The base environment omits private training")
    from plato.servers.fedavg_personalized import Server
    from plato.trainers import basic, diff_privacy

    temp_config.server.do_test = False
    if trainer != "private":
        temp_config.trainer.type = "diff_privacy"
    override = {"private": diff_privacy.Trainer, "basic": basic.Trainer}.get(trainer)
    server = Server(model=torch.nn.Linear(2, 2), trainer=override)
    with pytest.raises(ValueError, match="fedavg_personalized.*private.*round"):
        server.configure()
    assert server.current_round == 0


def test_only_the_client_factory_knows_its_trainer_is_private(temp_config):
    """A directly constructed server and client can both override the config."""
    pytest.importorskip("opacus", reason="The base environment omits private training")
    from plato.clients.simple import Client
    from plato.servers.fedavg_personalized import Server
    from plato.trainers.diff_privacy import Trainer

    temp_config.server.do_test = False
    server = Server(model=torch.nn.Linear(2, 2))
    server.configure()
    client = Client(model=torch.nn.Linear(2, 2), trainer=lambda **kw: Trainer(**kw))
    client.configure()
    response = server.customize_server_response({"id": 1, "current_round": 1}, 1)
    with pytest.raises(ValueError, match="fedavg_personalized.*private.*round"):
        client.lifecycle_strategy.process_server_response(client, response)
        client.configure()


class Run:
    """Drive the real round logic; only sockets, training and files are replaced."""

    def __init__(self, server_type=None, workers=2, per_round=2, **server_settings):
        from plato.servers import base, fedavg_personalized

        Config().clients.total_clients = 10
        Config().clients.per_round = per_round
        Config().trainer.rounds = 2
        Config().server.random_seed = 5
        for name, value in server_settings.items():
            setattr(Config().server, name, value)
        server: Any = (server_type or fedavg_personalized.Server)()
        self.server = server
        base.Server.configure(server)
        server.comm_simulation = False
        server.algorithm = SimpleNamespace(extract_weights=lambda: {"w": 0})
        server.sio = SimpleNamespace(emit=AsyncMock(), disconnect=AsyncMock())
        server.save_to_checkpoint = lambda: None
        server._send = self._send
        server._process_reports = self._aggregate
        server._close = self._close
        self.workers = [f"worker{i}" for i in range(1, workers + 1)]
        self.sent = deque()
        self.assigned = {}
        self.aggregated = []
        self.closed = False

    async def _send(self, sid, payload, client_id):
        self.sent.append((sid, client_id))
        self.assigned.setdefault(self.server.current_round, []).append((sid, client_id))

    async def _aggregate(self):
        self.aggregated.append(sorted(u.client_id for u in self.server.updates))

    async def _close(self):
        self.closed = self.server._closing = True

    async def register(self):
        for client_id, sid in enumerate(self.workers, start=1):
            await self.server.register_client(sid, client_id)

    async def finish(self, until=None, duration=lambda client_id: client_id):
        """Answer assignments in order until the run ends or nothing is left."""
        while self.sent and self.server.current_round != until:
            sid, client_id = self.sent.popleft()
            await _complete(
                self.server, sid, client_id, _report(client_id, duration(client_id))
            )

    def clients(self, current_round):
        return [client_id for _, client_id in self.assigned[current_round]]


@pytest.mark.parametrize("max_concurrency", [2, 1, None])
@pytest.mark.parametrize("simulate_wall_time", [True, False])
def test_local_workers_are_reused_until_every_client_is_personalized(
    temp_config, max_concurrency, simulate_wall_time
):
    from plato.servers import fedavg

    if max_concurrency is not None:
        Config().trainer.max_concurrency = max_concurrency
    workers = max_concurrency or 2

    async def scenario():
        settings = {"simulate_wall_time": simulate_wall_time}
        plain = Run(fedavg.Server, workers, **settings)
        run = Run(workers=workers, **settings)
        for each in (plain, run):
            await each.register()
            await each.finish()
            assert each.closed

        assert [run.assigned[i] for i in (1, 2)] == [plain.assigned[i] for i in (1, 2)]
        assert run.aggregated[:2] == plain.aggregated
        assert sorted(run.clients(3)) == run.aggregated[2] == EVERYONE
        assert {sid for sid, _ in run.assigned[3]} == set(run.workers)
        assert list(run.assigned) == [1, 2, 3]

    asyncio.run(scenario())


@pytest.mark.parametrize("gpus", [2, 3])
@pytest.mark.parametrize("max_concurrency", [1, None])
def test_several_gpus_share_the_personalization_round(
    monkeypatch, temp_config, gpus, max_concurrency
):
    if max_concurrency is not None:
        Config().trainer.max_concurrency = max_concurrency
    monkeypatch.setattr(Config, "gpu_count", staticmethod(lambda: gpus))

    async def scenario():
        run = Run()
        await run.register()
        await run.finish()
        assert run.closed
        assert run.aggregated[2] == EVERYONE

    asyncio.run(scenario())


def test_resumed_run_personalizes_once_with_the_usual_number_of_workers(temp_config):
    Config().trainer.max_concurrency = 2

    async def scenario():
        run = Run()
        run.server.current_round = 2
        run.server.resumed_session = True
        await run.register()
        await run.finish()
        assert run.closed
        assert run.aggregated == [EVERYONE]
        assert list(run.assigned) == [3]

    asyncio.run(scenario())


def test_every_connected_device_is_personalized_and_a_lost_one_is_left_out(
    temp_config,
):
    async def scenario():
        run = Run(workers=6, disable_clients=True)
        await run.register()
        await run.finish(until=3)
        assert sorted(run.clients(3)) == [1, 2, 3, 4, 5, 6]
        await run.server._client_disconnected("worker4")
        run.sent.remove(("worker4", 4))
        await run.finish()
        assert run.closed
        assert run.aggregated[2] == [1, 2, 3, 5, 6]

    asyncio.run(scenario())


def test_worker_lost_during_personalization_gives_its_client_to_another(temp_config):
    Config().trainer.max_concurrency = 2
    Config.general = SimpleNamespace(debug=False)

    async def scenario():
        run = Run()
        await run.register()
        await run.finish(until=3)
        sid, client_id = run.sent.popleft()
        await run.server._client_disconnected(sid)
        await run.finish()
        assert run.closed
        assert run.aggregated[2] == EVERYONE
        assert Counter(run.clients(3))[client_id] == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("max_concurrency", [2, None])
def test_simulated_asynchronous_run_drops_late_regular_updates(
    temp_config, max_concurrency
):
    if max_concurrency is not None:
        Config().trainer.max_concurrency = max_concurrency

    async def scenario():
        run = Run(
            synchronous=False,
            simulate_wall_time=True,
            minimum_clients_aggregated=1,
            staleness_bound=10,
        )
        await run.register()
        await run.finish(until=3)
        assert not run.server.reported_clients
        assert not run.server._queued_payload_bytes
        await run.finish()
        assert run.closed
        assert [len(clients) for clients in run.aggregated] == [1, 1, 10]
        assert sorted(run.clients(3)) == run.aggregated[2] == EVERYONE

    asyncio.run(scenario())


@pytest.mark.parametrize("configured", [None, 700])
def test_personalization_round_can_hold_an_update_from_every_client(
    temp_config, configured
):
    Config().trainer.max_concurrency = 2
    settings = {"max_payload_bytes": 1024**3, "max_report_bytes": 1024}
    if configured is not None:
        settings = {"max_buffered_bytes": configured * 1024**2}

    async def scenario():
        run = Run(**settings)
        held = run.server.transport_limits
        await run.register()
        await run.finish(until=3)
        limit = run.server.transport_limits.max_buffered_bytes
        if configured is None:
            assert held.max_buffered_bytes == 2 * (1024**3 + 1024)
            assert limit == 10 * (1024**3 + 1024)
        else:
            assert limit == held.max_buffered_bytes == configured * 1024**2

    asyncio.run(scenario())


@pytest.mark.parametrize("synchronous,share", [(True, 50), (False, 100)])
def test_all_clients_share_the_simulated_uplink(temp_config, synchronous, share):
    Config().trainer.max_concurrency = 2

    async def scenario():
        run = Run(
            synchronous=synchronous,
            simulate_wall_time=True,
            minimum_clients_aggregated=1,
        )
        assert run.server.uplink_bandwidth == share
        await run.register()
        await run.finish(until=3)
        assert run.server.uplink_bandwidth == 10

    asyncio.run(scenario())


async def _finish_regular_rounds(run, busy=1):
    """Answer one client per round while the first `busy` clients keep training."""
    await run.register()
    slow = [run.sent.popleft() for _ in range(busy)]
    for _ in range(2):
        sid, client_id = run.sent.popleft()
        await _complete(run.server, sid, client_id)
        await run.server._periodic_task()
    return slow


@pytest.mark.parametrize("max_concurrency", [3, None])
def test_real_clock_waits_for_busy_clients_and_drops_their_updates(
    temp_config, max_concurrency
):
    if max_concurrency is not None:
        Config().trainer.max_concurrency = max_concurrency

    async def scenario():
        run = Run(workers=3, per_round=3, **REAL_CLOCK)
        slow = await _finish_regular_rounds(run, busy=2)
        for sid, client_id in slow:
            await run.server._periodic_task()
            assert run.server.current_round == 2
            assert not run.sent and len(run.aggregated) == 2
            await _complete(run.server, sid, client_id)
        assert run.server.current_round == 3
        assert not run.server._queued_payload_bytes
        assert not run.server.client_payload
        await run.finish()
        assert run.closed
        assert sorted(run.clients(3)) == run.aggregated[2] == EVERYONE
        assert [len(clients) for clients in run.aggregated] == [1, 1, 10]
        assert {update.staleness for update in run.server.updates} == {0}

    asyncio.run(scenario())


@pytest.mark.parametrize("busy_since", ["first round", "last regular round"])
@pytest.mark.parametrize("lost", ["during the wait", "after the wait"])
def test_worker_lost_around_the_wait_does_not_stop_the_run(
    temp_config, busy_since, lost
):
    Config().trainer.max_concurrency = 2
    Config.general = SimpleNamespace(debug=False)

    async def scenario():
        run = Run(**REAL_CLOCK)
        if busy_since == "first round":
            slow = (await _finish_regular_rounds(run))[0]
        else:
            await run.register()
            await run.finish(until=2)
            slow = run.sent.popleft()
            await _complete(run.server, *run.sent.popleft())
            await run.server._periodic_task()
        assert run.server.current_round == 2
        if lost == "after the wait":
            await _complete(run.server, *slow)
            slow = run.sent.popleft()
        await run.server._client_disconnected(slow[0])
        await run.finish()
        assert run.closed
        assert run.aggregated[2] == EVERYONE
        again = [slow[1]] if lost == "after the wait" else []
        assert sorted(run.clients(3)) == sorted(EVERYONE + again)

    asyncio.run(scenario())


def test_wait_ends_when_a_busy_device_leaves(temp_config):
    async def scenario():
        run = Run(workers=6, disable_clients=True, **REAL_CLOCK)
        sid, client_id = (await _finish_regular_rounds(run))[0]
        assert run.server.current_round == 2
        await run.server._client_disconnected(sid)
        await run.finish()
        assert run.closed
        left = [device for device in range(1, 7) if device != client_id]
        assert sorted(run.clients(3)) == run.aggregated[2] == left
        assert len(run.aggregated) == 3

    asyncio.run(scenario())


class OneStepPerRound(FedAvgAggregationStrategy):
    """A strategy with its own update rule, which must not run in the final round."""

    async def aggregate_deltas(self, updates, deltas_received, context):
        average = await super().aggregate_deltas(updates, deltas_received, context)
        return {name: 0.5 * delta for name, delta in average.items()}


@pytest.mark.parametrize("strategy", [None, OneStepPerRound])
@pytest.mark.parametrize("server_test,client_test", [(0, 1), (1, 1), (1, 0)])
def test_final_round_measures_clients_and_keeps_the_global_model(
    tmp_path, monkeypatch, caplog, strategy, server_test, client_test
):
    from plato.servers import fedavg_personalized

    caplog.set_level(logging.INFO)
    config = build_minimal_config(rounds=2, clients_per_round=2)
    config["server"]["do_test"] = bool(server_test)
    config["clients"]["do_test"] = bool(client_test)
    config["results"] = {"types": "round, accuracy, accuracy_std"}
    with configure_environment(config, runtime_root=tmp_path):
        server: Any = fedavg_personalized.Server(
            model=lambda: torch.nn.Linear(2, 1),
            trainer=ComposableTrainer,
            datasource=lambda: SimpleNamespace(get_test_set=lambda: None),
            aggregation_strategy=strategy and strategy(),
        )
        server.configure()
        server._close = AsyncMock()
        start = {k: v.clone() for k, v in server.trainer.model.state_dict().items()}
        monkeypatch.setattr(server.trainer, "test", lambda *_: 0.75)
        events = []
        monkeypatch.setattr(server, "weights_received", lambda w: events.append(w) or w)
        monkeypatch.setattr(server, "weights_aggregated", events.append)

        async def scenario():
            for server.current_round in (1, 2):
                # No connected client: this starts a round without assignments.
                await server._select_clients()
                model = server.algorithm.extract_weights()
                server.updates = [
                    SimpleNamespace(
                        client_id=client_id,
                        payload={k: v + client_id for k, v in model.items()},
                        report=SimpleNamespace(
                            num_samples=1,
                            accuracy=accuracy,
                            processing_time=0,
                            comm_time=0,
                            training_time=0,
                        ),
                        staleness=0,
                    )
                    for client_id, accuracy in ((1, 0.2), (2, 0.6))
                ]
                await server._process_reports()
                await server.wrap_up()

        asyncio.run(scenario())
        server._close.assert_awaited_once()
        assert len(events) == 4
        root = Path(Config.params["checkpoint_path"])
        regular, final = (
            load_file(root / f"checkpoint_lenet5_{number}.safetensors")
            for number in (2, 3)
        )
        shift = 1.5 if strategy is None else 0.75
        kept = server.trainer.model.state_dict()
        for name, value in start.items():
            torch.testing.assert_close(regular[name], value + shift)
            assert torch.equal(final[name], regular[name])
            assert torch.equal(kept[name], regular[name])

        (path,) = Path(Config.params["result_path"]).glob("*.csv")
        rows = list(csv.DictReader(path.open()))
        assert [row["round"] for row in rows] == ["2", "3"]
        # The final row is about the clients, also if the server tests its model.
        expected = (0.4, 0.2) if client_test else (float("nan"), float("nan"))
        actual = [float(rows[1][key]) for key in ("accuracy", "accuracy_std")]
        assert actual == pytest.approx(expected, nan_ok=True)
        if server_test:
            assert float(rows[0]["accuracy"]) == 0.75
        assert ("still the global model of round 2" in caplog.text) == bool(server_test)
