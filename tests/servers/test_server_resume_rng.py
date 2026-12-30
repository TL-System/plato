"""Checkpoint continuation through the synchronous server entrypoint."""

import asyncio
import json
import random
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch
from safetensors import SafetensorError

from plato.config import Config
from plato.servers import fedavg_cs
from plato.trainers.composable import ComposableTrainer
from tests.integration.utils import build_minimal_config, configure_environment

POPULATION = list(range(1, 11))


@pytest.fixture(autouse=True)
def preserve_rng_states():
    """Keep these deterministic probes from changing other tests' RNG state."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


def runtime_config(central, seed):
    config = build_minimal_config(total_clients=10, clients_per_round=2)
    config["server"].update(do_test=False, disable_clients=False)
    config["trainer"]["rounds"] = 5
    if seed is None:
        del config["server"]["random_seed"]
    else:
        config["server"]["random_seed"] = seed
    if central:
        config["algorithm"].update(cross_silo=True, total_silos=2, local_rounds=1)
    return config


def make_server(server_type=None):
    """Use real configuration, trainer, checkpoint and selection implementations."""
    from plato.servers import fedavg

    server_type = server_type or fedavg.Server
    return server_type(model=lambda: torch.nn.Linear(2, 1), trainer=ComposableTrainer)


def intercept_process_launches(monkeypatch):
    from plato.servers import base

    launches = []
    monkeypatch.setattr(
        base.Server, "_start_clients", staticmethod(lambda **kw: launches.append(kw))
    )
    return launches


def assert_launch_branch(launches, central):
    assert len(launches) == 1
    assert launches[0].get("as_server", False) == central


def assert_numpy_state_equal(expected):
    actual = np.random.get_state()
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2:] == expected[2:]


def save_committed_round(unrelated_draws=0, server_type=None):
    server = make_server(server_type)
    server.configure()
    server.context.rng.seed(17)
    np.random.seed(19)
    np.random.random(5)
    prior = [server.choose_clients(POPULATION, 2) for _ in range(2)]
    assert prior == [[9, 7], [5, 6]]
    server.current_round = 2
    with torch.no_grad():
        server.trainer.model.weight.copy_(torch.tensor([[1.25, -2.5]]))
        server.trainer.model.bias.copy_(torch.tensor([0.75]))
    weights = {
        name: value.clone() for name, value in server.trainer.model.state_dict().items()
    }
    python_reference = random.Random()
    python_reference.setstate(server.context.rng.getstate())
    numpy_reference = np.random.RandomState()
    numpy_reference.set_state(np.random.get_state())
    for _ in range(unrelated_draws):
        random.random()
    global_python_state = random.getstate()
    selection_state = server.context.rng.getstate()
    server.save_to_checkpoint()
    # Writing a checkpoint must not reset either live Python stream or NumPy.
    assert random.getstate() == global_python_state
    assert server.context.rng.getstate() == selection_state
    assert_numpy_state_equal(numpy_reference.get_state())
    folder = Path(Config().params["checkpoint_path"])
    assert {path.name for path in folder.iterdir()} == {
        "checkpoint_lenet5_2.safetensors",
        "checkpoint_lenet5_2.safetensors.pkl",
        "random_state_2.json",
        "run.json",
    }
    uninterrupted = [select(server) for _ in range(3)]
    # The selection leaves the draws of everything else alone.
    assert random.getstate() == global_python_state
    return weights, python_reference, numpy_reference, uninterrupted


def select(server):
    return server.choose_clients(POPULATION, 2)


def test_unnamed_model_needs_a_constructor_and_gets_a_checkpoint(tmp_path):
    from plato.clients.transport import payload_path
    from plato.servers import fedavg

    config = runtime_config(False, 17)
    del config["trainer"]["model_name"]
    with configure_environment(config, runtime_root=tmp_path):
        server = fedavg.Server(model=lambda: torch.nn.Linear(2, 1))
        server.configure()
        server.current_round = 1
        server.save_to_checkpoint()
        folder = tmp_path / "checkpoints" / "custom"
        assert (folder / "checkpoint_custom_1.safetensors").is_file()
        assert payload_path(1, upload=False) == folder / "custom_1.pkl"
        with pytest.raises(ValueError, match=r"Set trainer\.model_name or supply"):
            fedavg.Server().configure()


def test_fresh_and_resumed_sessions_in_one_checkpoint_folder(tmp_path):
    with configure_environment(runtime_config(False, 17), runtime_root=tmp_path):
        first = make_server()
        first.configure()
        original = Config().params["session_id"]
        first.current_round = 1
        first.save_to_checkpoint()

        fresh = make_server()
        fresh.configure()
        assert Config().params["session_id"] != original

        fresh._resume_from_checkpoint()
        assert Config().params["session_id"] == original


@pytest.mark.parametrize("central", [False, True], ids=["ordinary", "central"])
@pytest.mark.parametrize("seed", [17, None], ids=["configured-seed", "no-seed"])
@pytest.mark.parametrize("unrelated_draws", [0, 1, 13], ids=["zero", "one", "many"])
def test_actual_checkpoint_continues_selection_through_run(
    monkeypatch, tmp_path, central, seed, unrelated_draws
):
    with configure_environment(runtime_config(central, seed), runtime_root=tmp_path):
        weights, python_reference, numpy_reference, uninterrupted = (
            save_committed_round(unrelated_draws)
        )
        session_id = Config().params["session_id"]
        expected = [python_reference.sample(POPULATION, 2) for _ in range(3)]
        assert expected[0] == [5, 3]
        assert uninterrupted == expected
        python_state = random.getstate()
        random.seed(99)
        np.random.seed(98)
        server = make_server()
        launches = intercept_process_launches(monkeypatch)
        Config().args.resume = True
        observed = []

        def capture_start():
            assert server.current_round == 2
            assert not server.training_started
            assert Config().params["session_id"] == session_id
            assert server.context.current_round == 2
            assert random.getstate() == python_state
            assert_numpy_state_equal(numpy_reference.get_state())
            for name, value in server.trainer.model.state_dict().items():
                assert torch.equal(value, weights[name])
            for _ in range(3):
                observed.append(select(server))
                assert np.random.random() == numpy_reference.random_sample()

        # Replace only the external socket listener and child-process launches.
        monkeypatch.setattr(server, "start", capture_start)
        server.run()
        assert_launch_branch(launches, central)
        assert observed == expected
        assert server.context.rng.getstate() == python_reference.getstate()


@pytest.mark.parametrize("central", [False, True], ids=["ordinary", "central"])
@pytest.mark.parametrize("seed", [17, None], ids=["configured-seed", "no-seed"])
def test_fresh_run_keeps_configured_seed_or_initial_selection_state(
    monkeypatch, tmp_path, central, seed
):
    with configure_environment(runtime_config(central, seed), runtime_root=tmp_path):
        random.seed(31)
        np.random.seed(29)
        numpy_reference = np.random.RandomState()
        numpy_reference.set_state(np.random.get_state())
        server = make_server()
        reference = random.Random()
        reference.setstate(server.context.rng.getstate())
        if seed is not None:
            reference.seed(seed)
        expected = [reference.sample(POPULATION, 2) for _ in range(3)]
        launches = intercept_process_launches(monkeypatch)
        observed = []

        def capture_start():
            assert server.current_round == 0
            assert not server.training_started
            if seed is not None:
                # Other draws repeat with the seed, but are not those of the selection.
                others = random.random()
                assert others == random.Random(f"server {seed}").random()
                assert others != random.Random(seed).random()
            for _ in range(3):
                before = random.getstate()
                observed.append(select(server))
                assert random.getstate() == before
                assert np.random.random() == numpy_reference.random_sample()

        monkeypatch.setattr(server, "start", capture_start)
        server.run()
        assert_launch_branch(launches, central)
        assert observed == expected
        assert server.context.rng.getstate() == reference.getstate()


@pytest.mark.parametrize("central", [False, True], ids=["ordinary", "central"])
@pytest.mark.parametrize(
    "filename,error",
    [
        ("run.json", SystemExit),
        ("random_state_2.json", json.JSONDecodeError),
        ("checkpoint_lenet5_2.safetensors", SafetensorError),
        ("checkpoint_lenet5_2.safetensors", OSError),
    ],
)
def test_malformed_resume_propagates_before_process_or_socket_start(
    monkeypatch, tmp_path, central, filename, error
):
    with configure_environment(runtime_config(central, 17), runtime_root=tmp_path):
        save_committed_round()
        root = Path(Config().params["checkpoint_path"])
        (root / filename).write_bytes(b"broken")
        if error is OSError:
            (root / filename).unlink()
        server = make_server()
        launches = intercept_process_launches(monkeypatch)
        Config().args.resume = True
        external_starts = []
        monkeypatch.setattr(server, "start", lambda: external_starts.append("socket"))
        monkeypatch.setattr(
            server, "_periodic", lambda _: external_starts.append("periodic")
        )
        with pytest.raises(error):
            server.run()
        assert launches == []
        assert external_starts == []


@pytest.mark.parametrize(
    "personalized,rounds,starts",
    [
        (False, 2, False),
        (False, 3, True),  # interrupted, stopped early, or given more rounds
        (True, 1, False),
        (True, 2, True),  # only the personalization round is left
        (True, 3, True),
    ],
)
def test_resume_starts_only_an_unfinished_run(
    monkeypatch, tmp_path, caplog, personalized, rounds, starts
):
    from plato.servers import fedavg, fedavg_personalized

    kind = fedavg_personalized.Server if personalized else fedavg.Server
    config = runtime_config(False, 17)
    config["trainer"]["rounds"] = 2
    if personalized:
        config["algorithm"]["type"] = "fedavg_personalized"
    with configure_environment(config, runtime_root=tmp_path):
        save_committed_round(server_type=kind)
    config["trainer"]["rounds"] = rounds
    with configure_environment(config, runtime_root=tmp_path):
        server = make_server(kind)
        launches = intercept_process_launches(monkeypatch)
        Config().args.resume = True
        started = []
        monkeypatch.setattr(server, "start", lambda: started.append(True))
        server.run()
        assert bool(launches) == bool(started) == starts
        assert ("already finished" in caplog.text) == (not starts)


@pytest.mark.parametrize("resumed", [False, True])
def test_personalization_takes_one_round_after_the_last_regular_one(tmp_path, resumed):
    from plato.servers import fedavg_personalized

    config = runtime_config(False, 17)
    config["trainer"]["rounds"] = 2
    with configure_environment(config, runtime_root=tmp_path):
        server = make_server(fedavg_personalized.Server)
        server.configure()
        server._close = AsyncMock()
        if not resumed:
            for server.current_round in (1, 2):
                asyncio.run(server.wrap_up())
        server._close.assert_not_awaited()
        server.current_round = 3
        asyncio.run(server.wrap_up())
        server._close.assert_awaited_once()


@pytest.mark.parametrize(
    "target,measured,resumed_target,starts",
    [
        ("target_accuracy", 0.6, 0.5, False),
        ("target_accuracy", 0.6, 0.7, True),  # the user raised the target
        ("target_accuracy", 0.4, 0.5, True),  # interrupted before the target
        ("target_accuracy", float("nan"), 0.5, True),
        ("target_accuracy", 0.0, 0.0, False),
        ("target_reward", -1.0, -1.0, False),
        ("target_reward", -1.0, -0.5, True),
        ("target_perplexity", 4.0, 5.0, False),
        ("target_perplexity", 4.0, 3.0, True),
        ("target_perplexity", 6.0, 5.0, True),
    ],
)
def test_resume_stops_after_a_reached_target(
    monkeypatch, tmp_path, caplog, target, measured, resumed_target, starts
):
    config = runtime_config(False, 17)
    config["server"]["do_test"] = True
    config["trainer"].pop("target_accuracy", None)
    with configure_environment(config, runtime_root=tmp_path):

        def configured_server():
            server = make_server()
            server.init_trainer()
            strategy = server.trainer.testing_strategy
            strategy.metric = target.removeprefix("target_")
            strategy.higher_is_better = strategy.metric != "perplexity"
            monkeypatch.setattr(server, "_load_test_data", lambda: None)
            return server

        first = configured_server()
        first._close = AsyncMock()
        first.current_round = 2
        first.accuracy = measured
        asyncio.run(first.wrap_up())

        Config().trainer[target] = resumed_target
        resumed = configured_server()
        launches = intercept_process_launches(monkeypatch)
        Config().args.resume = True
        started = []
        monkeypatch.setattr(resumed, "start", lambda: started.append(True))
        resumed.run()
        assert bool(launches) == bool(started) == starts
        assert (f"trainer.{target}" in caplog.text) == (not starts)


def test_regular_rounds_of_a_personalized_run_ignore_the_target(monkeypatch, tmp_path):
    from plato.servers import fedavg_personalized

    config = runtime_config(False, 17)
    config["server"]["do_test"] = True
    config["trainer"].update(rounds=5, target_accuracy=0.5)
    with configure_environment(config, runtime_root=tmp_path):
        servers = [make_server(fedavg_personalized.Server) for _ in range(2)]
        for server in servers:
            monkeypatch.setattr(server, "configure", server.init_trainer)
        first, resumed = servers
        first.init_trainer()
        first._close = AsyncMock()
        first.current_round, first.accuracy = 2, 0.6
        asyncio.run(first.wrap_up())
        first._close.assert_not_awaited()

        launches = intercept_process_launches(monkeypatch)
        Config().args.resume = True
        monkeypatch.setattr(resumed, "start", lambda: None)
        resumed.run()
        assert launches


def test_each_edge_server_selects_clients_from_the_configured_seed(
    temp_config, monkeypatch
):
    """Selections follow the seed, the silo and the global round, also on resume."""
    Config().clients.total_clients = 40
    Config().clients.per_round = 8
    Config().algorithm.update(cross_silo=True, total_silos=2, local_rounds=2)
    Config().args.port = 8001

    async def select(server, for_next_batch=False):
        server.current_round += 1
        # Other draws of the server repeat, too.
        selections.append([*server.choose_clients(range(20), 4), random.random()])

    def selected(edge, *global_rounds, seed=1):
        """Return the positions in the silo's pool that one process selects."""
        Config().args.id = 40 + edge
        Config().server.random_seed = seed
        server = fedavg_cs.Server()
        selections.clear()
        for server.current_global_round in global_rounds:
            server.current_round = 0
            server._round_requested = True
            for _ in range(2):
                asyncio.run(server._select_clients())
        return list(selections)

    selections = []
    monkeypatch.setattr(fedavg_cs.fedavg.Server, "_select_clients", select)
    first = selected(1, 1, 2)
    assert len({tuple(clients) for clients in first}) == 4
    assert selected(1, 1, 2) == first
    assert selected(1, 2) == first[2:]
    assert selected(2, 1, 2) != first
    assert selected(1, 1, 2, seed=2) != first
