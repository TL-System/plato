"""Client selection with real reports and the server's checkpoint stream."""

import asyncio
import importlib
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from plato.clients import simple
from plato.config import Config
from plato.servers.strategies.base import ServerContext
from tests.integration.utils import build_minimal_config, configure_environment
from tests.test_utils.fakes import train

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/client_selection"


def example_server(name, monkeypatch):
    if name == "pisces":
        pytest.importorskip("sklearn", reason="Installed by the Pisces example")
    if name == "polaris":
        pytest.importorskip("cvxopt", reason="Installed by the Polaris example")
    monkeypatch.syspath_prepend(str(EXAMPLES / name))
    return importlib.import_module(f"{name}_server").Server


def update(client_id, samples=100, loss=1.0, staleness=0):
    report = SimpleNamespace(
        num_samples=samples,
        valuation=loss,
        statistical_utility=samples * loss,
        moving_loss_norm=loss,
        start_round=1,
        training_time=2.0,
        processing_time=0.25,
        comm_time=0.5,
    )
    return SimpleNamespace(client_id=client_id, report=report, staleness=staleness)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["oort", "pisces"])
def test_reused_worker_reports_utility_for_each_visit(tmp_path, monkeypatch, name):
    monkeypatch.syspath_prepend(str(EXAMPLES / name))
    config = build_minimal_config()
    config["trainer"]["max_concurrency"] = 1
    with configure_environment(config, runtime_root=tmp_path) as env:
        env.args.id = 1
        trainer = importlib.import_module(f"{name}_trainer").Trainer
        reporting = importlib.import_module(f"{name}_client")
        client = simple.Client(
            model=torch.nn.Linear(2, 2, bias=False),
            trainer=trainer,
            reporting_strategy=(
                reporting.OortReportingStrategy()
                if name == "oort"
                else reporting.PiscesReportingStrategy(loss_decay=1e-2)
            ),
        )
        client.configure()
        # Zero logits give a loss of log(2) for every row.
        client.trainset = torch.utils.data.TensorDataset(
            torch.zeros(2, 2), torch.tensor([0, 1])
        )
        for indices in ([0, 1], [1]):
            client.sampler = indices
            report, _ = asyncio.run(train(client))
            expected = len(indices) * math.log(2)
            assert report.statistical_utility == pytest.approx(expected)


@pytest.mark.parametrize("name", ["afl", "oort", "pisces", "polaris"])
def test_selection_repeats_and_resumes_exactly(temp_config, monkeypatch, name):
    server_type = example_server(name, monkeypatch)
    temp_config.clients.total_clients = 16
    temp_config.clients.per_round = 4
    temp_config.trainer.rounds = 10
    temp_config.server.do_test = False
    temp_config.server.random_seed = 17
    temp_config.server.exploration_factor = 0.5
    temp_config.server.desired_duration = 50
    temp_config.server.step_window = 2
    temp_config.server.penalty = 2
    temp_config.server.robustness = True
    pool = list(range(1, 17))

    def learn(server, number):
        """Give the server what it would learn from the clients in one round."""
        updates = [update(i, loss=1 + i % 5, staleness=i % 2) for i in pool[number::3]]
        if name == "oort":
            for received in updates:  # Its clients report NumPy's single precision.
                received.report.statistical_utility = np.float32(received.client_id / 3)
        server.client_selection_strategy.on_reports_received(updates, server.context)
        if name == "pisces":
            for i in pool[number::3]:
                server.aggregation_strategy.client_staleness[i].append(i % 2)
        if name == "polaris":
            server.context.state["polaris"]["local_gradient_bounds"][number] = number
            server.aggregation_strategy.unexplored_clients.discard(number)

    def run(noise, resume=False):
        temp_config.args.resume = resume
        server = server_type(model=lambda: torch.nn.Linear(1, 1))
        draws = []

        def select():
            random.seed(noise)
            np.random.seed(noise)
            for number in range(server.current_round + 1, 7):
                server.current_round = server.context.current_round = number
                draws.append(server.choose_clients(pool, 4))
                learn(server, number)
                if number == 3 and not resume:
                    server.save_to_checkpoint()

        monkeypatch.setattr(server, "_start_clients", lambda: None)
        monkeypatch.setattr(server, "start", select)
        server.run()
        server.save_extra(7)
        (state,) = server.extra_path(7, "").parent.glob("extra_7_*")
        return draws, state.read_text(), vars(server.aggregation_strategy)

    draws, learned, aggregation = run(1)
    assert len({tuple(selected) for selected in draws}) > 1
    assert run(7)[0] == draws
    temp_config.server.random_seed = 42
    resumed = run(2, resume=True)
    assert resumed[:2] == (draws[3:], learned)
    if name == "pisces":
        assert resumed[2]["client_staleness"] == aggregation["client_staleness"]
    assert run(1)[0] != draws


def test_oort_fills_only_missing_slots_by_participation_count(temp_config, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / "oort"))
    oort = importlib.import_module("oort_selection_strategy")
    strategy = oort.OortSelectionStrategy(blacklist_num=1)
    context = ServerContext()
    context.total_clients = 5
    strategy.setup(context)
    for round_, pool in enumerate(([1, 2, 3], [1, 2, 3], [1, 3], [1]), 1):
        context.current_round = round_
        selected = strategy.select_clients(pool, len(pool), context)
        assert set(selected) == set(pool)
        strategy.on_reports_received([update(i) for i in selected], context)

    # Client 5 is busy. All other eligible clients precede those over the limit.
    assert strategy.select_clients([1, 2, 3, 4], 2, context) == [4, 2]
    assert strategy.select_clients([1, 3], 1, context) == [3]


def test_pisces_clusters_loss_and_still_scores_by_sample_count(
    temp_config, monkeypatch
):
    server_type = example_server("pisces", monkeypatch)
    temp_config.server.robustness = True
    temp_config.server.reliability_credit_initial = 1
    context = ServerContext()
    context.total_clients = context.clients_per_round = 4
    strategy = server_type().client_selection_strategy
    strategy.setup(context)
    reports = [update(1, 10), update(2, 100), update(3, 200), update(4, 20, 5)]
    strategy.on_reports_received(reports, context)
    assert strategy.detected_corrupted_clients == [4]
    assert strategy.client_last_latency[1] == 2.75
    assert strategy.client_utilities[2] == 10 * strategy.client_utilities[1]


@pytest.mark.parametrize("window, mean", [(None, 1), (2, 2.5)])
def test_pisces_uses_only_history_window(temp_config, monkeypatch, window, mean):
    server_type = example_server("pisces", monkeypatch)
    temp_config.server.staleness_history_window = 1
    if window is not None:
        temp_config.server.history_window = window
    server = server_type()
    for strategy in (server.client_selection_strategy, server.aggregation_strategy):
        strategy.setup(server.context)
        strategy.client_staleness[1] = [0, 0, 0, 0, 5]
        assert strategy._calculate_staleness_factor(1) == pytest.approx(1 / (1 + mean))


def test_polaris_solves_p4_for_the_available_clients(temp_config, monkeypatch):
    strategy = example_server("polaris", monkeypatch)().client_selection_strategy
    context = ServerContext()
    context.total_clients = 4
    strategy.setup(context)
    reports = [update(1, 3), update(3, 2, staleness=3), update(4, 5, staleness=1)]
    strategy.on_reports_received(reports, context)
    context.state["polaris"]["local_gradient_bounds"][:] = [2, 10, 3, 1]
    q = strategy._calculate_selection_probability([4, 1, 3])
    assert np.all(q > 0)
    assert q.sum() == pytest.approx(1)
    # At the constrained minimum all partial derivatives agree (P4, Eq. 23).
    p = np.array([0.5, 0.3, 0.2])
    g = np.array([1, 2, 3])
    tau = np.array([2, 1, 4])
    derivative = p**2 * (tau * g - (g / q) ** 2)
    np.testing.assert_allclose(derivative, derivative[0], rtol=1e-5)


def test_polaris_results_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = EXAMPLES / "polaris/polaris_FEMNIST_LeNet5.toml"
    monkeypatch.setattr(sys, "argv", ["polaris.py", "-c", str(config)])
    results = Path(Config().params["result_path"]).resolve()
    assert results.is_relative_to(tmp_path / "runtime/results/polaris")
