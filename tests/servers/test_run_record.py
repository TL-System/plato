"""One record per model and run decides where `--resume` continues."""

import asyncio
import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from plato.callbacks.server import ServerCallback
from plato.config import Config
from plato.servers import base, diloco, fedavg, fedavg_personalized, pfedgraph
from plato.trainers.composable import ComposableTrainer
from tests.integration.utils import build_minimal_config, configure_environment


@pytest.fixture(autouse=True)
def preserve_rng_states():
    states = random.getstate(), np.random.get_state()
    yield
    random.setstate(states[0])
    np.random.set_state(states[1])


class Run:
    """Start servers in one folder without sockets or client processes."""

    def __init__(self, root, monkeypatch):
        self.root, self.monkeypatch = root, monkeypatch
        self.started = 0
        self.environment = None

    def start(self, *, rounds=3, model="lenet5", resume=False, server=None, **options):
        """Return a server that `run()` has prepared, and count real starts."""
        config = build_minimal_config(
            rounds=rounds, total_clients=10, clients_per_round=2, model_name=model
        )
        config["server"].update(do_test=False)
        for section, values in options.pop("config", {}).items():
            config.setdefault(section, {}).update(values)
        self.environment = configure_environment(config, runtime_root=self.root)
        self.environment.__enter__()
        self.monkeypatch.setattr(
            base.Server, "_start_clients", lambda *args, **kwargs: None
        )
        Config.args.resume = resume
        instance = (server or fedavg.Server)(
            model=lambda: torch.nn.Linear(2, 1), trainer=ComposableTrainer, **options
        )
        self.monkeypatch.setattr(instance, "_stop", lambda *args: None)

        def started():
            self.started += 1

        self.monkeypatch.setattr(instance, "start", started)
        instance.run()
        return instance

    def close(self):
        if self.environment is not None:
            self.environment.__exit__(None, None, None)
            self.environment = None

    @staticmethod
    def finish_round(server, value=None):
        """End the next round with a model of known weights."""
        server.current_round += 1
        server.choose_clients(list(range(1, 11)), 2)
        with torch.no_grad():
            for parameter in server.trainer.model.parameters():
                parameter.fill_(server.current_round if value is None else value)
        asyncio.run(server.wrap_up())


@pytest.fixture
def runs(tmp_path, monkeypatch):
    runs = Run(tmp_path, monkeypatch)
    yield runs
    runs.close()


def weight(server):
    return server.trainer.model.weight[0, 0].item()


def test_models_in_one_folder_keep_their_own_run(runs):
    alpha = runs.start(model="alpha")
    session = Config.params["session_id"]
    runs.finish_round(alpha, 7)
    expected = alpha.context.rng.getstate()
    runs.close()

    beta = runs.start(model="beta", config={"server": {"random_seed": 2}})
    runs.finish_round(beta)
    runs.finish_round(beta)
    runs.close()

    alpha = runs.start(model="alpha", resume=True)
    assert alpha.current_round == 1
    assert Config.params["session_id"] == session
    assert alpha.context.rng.getstate() == expected
    assert weight(alpha) == 7


def test_resume_never_continues_the_run_before_a_fresh_start(runs):
    runs.finish_round(runs.start())
    runs.close()
    runs.start()
    runs.close()
    started = runs.started
    with pytest.raises(SystemExit, match="without --resume"):
        runs.start(resume=True, rounds=4)
    assert runs.started == started



def test_more_rounds_extend_a_personalized_run(runs):
    server = runs.start(rounds=1, server=fedavg_personalized.Server)
    runs.finish_round(server, 5)
    regular = server.context.rng.getstate()
    runs.finish_round(server, 5)
    runs.close()

    started = runs.started
    runs.start(rounds=1, server=fedavg_personalized.Server, resume=True)
    runs.close()
    assert runs.started == started

    server = runs.start(rounds=2, server=fedavg_personalized.Server, resume=True)
    assert runs.started == started + 1
    assert server.current_round == 1
    assert server.context.rng.getstate() == regular
    assert weight(server) == 5
    runs.finish_round(server)
    assert not server._personalizing
    runs.finish_round(server)
    assert server._personalizing


@pytest.mark.parametrize("personalized", [False, True])
def test_interrupted_export_is_repeated_without_training_or_callbacks(
    runs, personalized
):
    class Closing(ServerCallback):
        def on_server_will_close(self, server, **kwargs):
            pytest.fail("A resumed export must not call callbacks again.")

    kind = fedavg_personalized.Server if personalized else fedavg.Server
    server = runs.start(rounds=1, server=kind, callbacks=[Closing])
    if personalized:
        runs.finish_round(server, 4)
    save = server.trainer.save_model

    def interrupted(filename=None, location=None):
        if filename is None:
            raise KeyboardInterrupt
        save(filename, location)

    server.trainer.save_model = interrupted
    with pytest.raises(KeyboardInterrupt):
        runs.finish_round(server, 4)
    exported = Path(Config.params["model_path"], "lenet5.safetensors")
    assert not exported.exists()
    runs.close()

    started = runs.started
    runs.start(rounds=1, server=kind, callbacks=[Closing], resume=True)
    runs.close()
    assert load_file(exported)["weight"].eq(4).all()
    exported.unlink()
    runs.start(rounds=1, server=kind, callbacks=[Closing], resume=True)
    assert not exported.exists()  # The second start has nothing left to do.
    assert runs.started == started



def test_a_reused_process_id_keeps_the_earlier_results(runs):
    options = {
        "config": {
            "clients": {"do_test": True},
            "results": {"record_clients_accuracy": True},
        }
    }
    for number in (1, 2, 3):
        server = runs.start(**options, resume=number == 3)
        results = Path(Config.params["result_path"])
        server.callback_handler.call_event("on_clients_processed", server)
        runs.finish_round(server)
        runs.close()
        files = sorted(results.glob("*.csv"))
        assert len(files) == 2 * number
        for path in files:
            rows = list(csv.reader(path.open()))
            assert len(rows) == (1 if path.stem.endswith("accuracy") else 2)


def test_interruption_before_the_record_resumes_the_round_before(runs, monkeypatch):
    server = runs.start()
    runs.finish_round(server)
    expected = server.context.rng.getstate()
    monkeypatch.setattr(
        server, "_write_record", lambda **changes: pytest.exit("interrupted")
    )
    with pytest.raises(pytest.exit.Exception):
        runs.finish_round(server)
    runs.close()

    server = runs.start(resume=True)
    assert server.current_round == 1
    assert server.context.rng.getstate() == expected
    assert weight(server) == 1


def test_hooks_save_before_the_record_and_load_first(runs):
    class Method(fedavg.Server):
        value = 0

        def save_extra(self, round_number):
            record = self._record_path().read_text()
            assert f'"round": {round_number - 1}' in record
            self.extra_path(round_number, "value.txt").write_text(str(self.value))

        def load_extra(self, round_number):
            assert self.current_round == 0 and not self.training_started
            self.value = int(self.extra_path(round_number, "value.txt").read_text())

    server = runs.start(server=Method)
    for server.value in (11, 12):
        runs.finish_round(server)
    folder = Path(Config.params["checkpoint_path"])
    runs.close()
    # A method's state can hold a model for each client, so only one round stays.
    assert [path.name for path in folder.glob("extra_*")] == ["extra_2_value.txt"]
    server = runs.start(server=Method, resume=True)
    assert server.value == 12


def test_pfedgraph_continues_with_the_models_of_its_clients(runs):
    server = runs.start(server=pfedgraph.Server)
    initial = server.aggregation_strategy.initial_weights
    models = {
        client_id: {name: value + client_id for name, value in initial.items()}
        for client_id in (2, 10)
    }
    server.client_models = models
    runs.finish_round(server)
    runs.close()

    server = runs.start(server=pfedgraph.Server, resume=True)
    torch.testing.assert_close(server.client_models, models, rtol=0, atol=0)
    torch.testing.assert_close(
        server.aggregation_strategy.initial_weights, initial, rtol=0, atol=0
    )
    server.selected_client_id = 10
    assert server.customize_server_payload("global") is server.client_models[10]


DILOCO = {
    "server": diloco.Server,
    "config": {
        "clients": {"per_round": 10},
        "trainer": {"local_steps_per_round": 2},
    },
}
PERSONALIZED = {
    "server": fedavg_personalized.Server,
    "config": {"algorithm": {"type": "fedavg_personalized"}},
}


@pytest.mark.parametrize(
    "earlier,resumed",
    [
        ([DILOCO, {}], DILOCO),  # The momentum of the first run is still there.
        ([DILOCO], {}),
        ([PERSONALIZED], {}),
        ([{}], PERSONALIZED),
    ],
    ids=["stale", "diloco", "personalized", "regular"],
)
def test_resume_refuses_the_run_of_another_method(runs, earlier, resumed):
    for method in earlier:
        server = runs.start(rounds=1, **method)
        for _ in range(server._last_round()):
            runs.finish_round(server)
        folder = Path(Config.params["checkpoint_path"])
        runs.close()
    files = {path: path.read_bytes() for path in folder.iterdir()}

    started = runs.started
    with pytest.raises(SystemExit, match="from the method .*server.checkpoint_path"):
        runs.start(rounds=2, resume=True, **resumed)
    assert runs.started == started
    assert {path: path.read_bytes() for path in folder.iterdir()} == files


def test_a_record_without_a_method_is_from_another_method(runs):
    server = runs.start()
    runs.finish_round(server)
    path = server._record_path()
    record = json.loads(path.read_text())
    del record["method"]
    path.write_text(json.dumps(record))
    runs.close()
    with pytest.raises(SystemExit, match="from the method None"):
        runs.start(resume=True)


def test_a_server_that_saves_nothing_more_resumes_a_fedavg_run(runs):
    """The gradient leakage attack continues the model of a FedAvg training."""

    class Attack(fedavg.Server):
        pass

    runs.finish_round(runs.start(rounds=1), 6)
    runs.close()
    server = runs.start(server=Attack, rounds=2, resume=True)
    assert (server.current_round, weight(server)) == (1, 6)


def test_a_damaged_record_stops_with_a_clear_error(runs):
    server = runs.start()
    runs.finish_round(server)
    server._record_path().write_text('{"round": ')
    runs.close()
    with pytest.raises(SystemExit, match="without --resume"):
        runs.start(resume=True)
