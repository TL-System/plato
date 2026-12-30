"""Tests for the split learning server and its client selection strategy."""

import asyncio
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from plato.algorithms.split_learning import Algorithm
from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.split_learning import SplitLearningTrainingStrategy
from plato.config import Config
from plato.servers.strategies.base import ServerContext
from plato.servers.strategies.client_selection import (
    SplitLearningSequentialSelectionStrategy,
)
from plato.trainers import lr_schedulers
from plato.trainers.split_learning import Trainer


def _build_context(seed: int = 1234) -> ServerContext:
    """Helper to construct a server context with deterministic PRNG."""
    context = ServerContext()
    context.rng.seed(seed)
    context.server = SimpleNamespace(next_client=True)
    return context


def test_split_learning_reuses_client_until_release():
    """Ensure the same client is reused while gradients are exchanged."""
    context = _build_context()
    strategy = SplitLearningSequentialSelectionStrategy()
    strategy.setup(context)

    clients_pool = [1, 2, 3]

    first_selection = strategy.select_clients(clients_pool, 1, context)
    assert len(first_selection) == 1
    server = context.server
    assert server is not None
    assert server.next_client is False

    second_selection = strategy.select_clients(clients_pool, 1, context)
    assert second_selection == first_selection
    server = context.server
    assert server is not None
    assert server.next_client is False


def test_split_learning_cycles_through_clients():
    """Ensure clients are served sequentially before re-shuffling."""
    context = _build_context()
    strategy = SplitLearningSequentialSelectionStrategy()
    strategy.setup(context)

    clients_pool = [1, 2, 3]
    selected_clients = []

    # First client
    selection = strategy.select_clients(clients_pool, 1, context)
    selected_clients.append(selection[0])

    # Release twice to collect the remaining clients.
    for _ in range(2):
        server = context.server
        assert server is not None
        server.next_client = True
        strategy.release_current_client(context)
        selection = strategy.select_clients(clients_pool, 1, context)
        selected_clients.append(selection[0])

    assert set(selected_clients) == set(clients_pool)
    assert len(selected_clients) == len(clients_pool)

    # After all clients have been used, releasing again should regenerate order.
    server = context.server
    assert server is not None
    server.next_client = True
    strategy.release_current_client(context)
    new_selection = strategy.select_clients(clients_pool, 1, context)
    assert new_selection[0] in clients_pool
    assert new_selection[0] in selected_clients


def test_split_learning_rejects_multiple_clients():
    """Ensure the strategy enforces single-client-per-round semantics."""
    context = _build_context()
    strategy = SplitLearningSequentialSelectionStrategy()
    strategy.setup(context)

    with pytest.raises(AssertionError):
        strategy.select_clients([1, 2], 2, context)


def test_split_server_keeps_trained_layers_tests_and_advances(
    temp_config, fake_datasource_cls, monkeypatch
):
    from plato.servers.split_learning import Server

    Config().clients.per_round = 1
    Config().trainer.type = Config().algorithm.type = "split_learning"

    class SplitModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.front = nn.Linear(1, 1, bias=False)
            self.back = nn.Linear(1, 1, bias=False)
            self.layers = ["front", "back"]
            self.cut_layer = "front"

    server = Server(model=SplitModel, datasource=fake_datasource_cls)
    server.configure()
    first = server.choose_clients([1, 2], 1)
    algorithm = server.require_algorithm()
    test = Mock(return_value=0.75)
    monkeypatch.setattr(server.require_trainer(), "test", test)

    def train(features, sampler):
        assert sampler.num_samples() == 2
        algorithm.load_weights({"back.weight": torch.tensor([[8.0]])})

    monkeypatch.setattr(algorithm, "train", train)

    def receive(kind, payload):
        server.current_round += 1
        report = SimpleNamespace(
            type=kind,
            num_samples=2,
            accuracy=0,
            processing_time=0,
            training_time=0,
            comm_time=0,
        )
        server.updates = [
            SimpleNamespace(client_id=first[0], report=report, payload=payload)
        ]
        asyncio.run(server._process_reports())

    front = {"front.weight": torch.tensor([[3.0]])}
    with pytest.raises(ValueError, match="weights"):
        receive("weights", front)
    features = [(torch.ones(2, 1), torch.zeros(2))]
    receive("features", features)
    assert server.phase == "gradient"
    assert server.choose_clients([1, 2], 1) == first
    test.assert_not_called()

    before = algorithm.extract_weights()
    with pytest.raises(ValueError, match="unknown"):
        receive("unknown", front)
    with pytest.raises(TypeError, match="front.weight"):
        receive("weights", {"front.weight": None})
    for invalid in ({}, {**front, "back.weight": torch.tensor([[-1.0]])}):
        with pytest.raises(ValueError, match="front"):
            receive("weights", invalid)
        torch.testing.assert_close(algorithm.extract_weights(), before)
        assert server.phase == "gradient"
        test.assert_not_called()

    receive("weights", front)
    weights = algorithm.extract_weights()
    assert weights["front.weight"].item() == 3
    assert weights["back.weight"].item() == 8
    test.assert_called_once_with(server.testset, server.testset_sampler)
    assert server.accuracy == 0.75
    assert server.server_payload(first[0]) == (None, "prompt")
    assert server.choose_clients([1, 2], 1) != first


@pytest.mark.parametrize("others", [[], [2]])
def test_lost_client_restarts_its_turn(
    temp_config, fake_datasource_cls, monkeypatch, others
):
    """A device that comes back must not get gradients it has already used."""
    from plato.servers.split_learning import Server

    config = temp_config
    config.clients.update(per_round=1, iteration=2)
    config.server.update(disable_clients=True, do_test=False)
    config.trainer.type = config.algorithm.type = "split_learning"
    server = Server(model=TwoLayers, datasource=fake_datasource_cls)
    server.configure()
    server.clients = {f"device-{i}": i for i in [1, 3, *others]}
    assigned = []

    async def assign(sid, client_id):
        assigned.append(client_id)

    monkeypatch.setattr(server, "_send_assignment", assign)
    monkeypatch.setattr(server, "_wait_for_device", lambda: None)
    monkeypatch.setattr(server.context.rng, "shuffle", lambda clients: None)

    context = ClientContext()
    context.client_id = 1
    context.sampler = Partition()
    context.trainset = TensorDataset(torch.randn(8, 3), torch.arange(8) % 2)
    model = TwoLayers()
    context.trainer = Trainer(model=model)
    context.trainer.set_client_id(1)
    context.algorithm = Algorithm(context.trainer)
    client = SplitLearningTrainingStrategy()
    client.setup(context)

    def exchange(arrives=True):
        client.load_payload(context, server.server_payload(context.client_id))
        report, payload = asyncio.run(client.train(context))
        if report.type == "weights":
            assert set(payload) == {"front.weight", "front.bias"}
            if not arrives:
                # A processor can edit the outgoing tensors before a disconnect.
                payload["front.weight"].zero_()
                saved = context.state["split_learning"]["contexts"][1]
                assert torch.equal(saved["front.weight"], model.front.weight)
                assert set(saved) == set(model.state_dict())
        if arrives:
            asyncio.run(
                server.aggregation_strategy.aggregate_weights(
                    [SimpleNamespace(report=report)], {}, [payload], server.context
                )
            )
        return report.type

    asyncio.run(server._select_clients())
    assert [exchange(), exchange(), exchange(arrives=False)][-1] == "weights"

    # A device that only waits for its turn leaves first, then the one that trains.
    asyncio.run(server._client_disconnected("device-3"))
    assert server.phase == "gradient"
    asyncio.run(server._client_disconnected("device-1"))
    assert assigned == [1, *others]

    server.clients["device-1"] = 1
    assert [exchange(), exchange(), exchange()] == ["features", "features", "weights"]

    # In its next turn it leaves before it can apply a gradient.
    layers = model.front.state_dict()
    trained = {name: value.clone() for name, value in layers.items()}
    assert exchange() == "features"
    server.selected_clients = [1]
    asyncio.run(server._client_disconnected("device-1"))
    assert exchange() == "features"
    torch.testing.assert_close(layers, trained, rtol=0, atol=0)


class TwoLayers(nn.Module):
    layers = ["front", "back"]
    cut_layer = "front"

    def __init__(self):
        super().__init__()
        self.front = nn.Linear(3, 4)
        self.back = nn.Linear(4, 2)

    def forward_to(self, inputs):
        return torch.tanh(self.front(inputs))

    def forward_from(self, inputs):
        return self.back(inputs)

    def forward(self, inputs):
        return self.back(self.forward_to(inputs))


def test_split_server_saves_a_checkpoint_after_each_turn(
    temp_config, fake_datasource_cls, monkeypatch
):
    """Resuming goes back to the last finished turn, or finds the finished run."""
    from plato.servers.split_learning import Server

    config = temp_config
    config.clients.update(per_round=1, iteration=2)
    config.server.do_test = False
    config.trainer.type = config.algorithm.type = "split_learning"
    # Two turns of three rounds, and one that the end of the run cuts short.
    config.trainer.rounds = 7

    def start():
        server = Server(model=TwoLayers, datasource=fake_datasource_cls)
        server.configure()
        monkeypatch.setattr(server.require_trainer(), "test", Mock(return_value=0.5))
        return server

    def resume():
        server = start()
        server._resume_from_checkpoint()
        bias = server.require_algorithm().extract_weights()["back.bias"]
        assert server.server_payload(1) == (None, "prompt")
        return server.current_round, bias

    server = start()
    monkeypatch.setattr(server, "_stop", lambda: None)
    algorithm = server.require_algorithm()
    features = [(torch.ones(2, 4), torch.zeros(2, dtype=torch.long))]
    trained = {}
    with pytest.raises(SystemExit, match="no completed round"):
        resume()
    for server.current_round in range(1, 8):
        ends_turn = server.current_round % 3 == 0
        server.updates = [
            SimpleNamespace(
                client_id=1,
                payload=algorithm.extract_front_weights() if ends_turn else features,
                report=SimpleNamespace(
                    type="weights" if ends_turn else "features",
                    num_samples=2,
                    accuracy=0,
                    processing_time=0,
                    training_time=0,
                    comm_time=0,
                ),
            )
        ]
        asyncio.run(server._process_reports())
        asyncio.run(server.wrap_up())
        trained[server.current_round] = algorithm.extract_weights()["back.bias"]
        if server.current_round in (5, 7):
            last = {5: 3, 7: 7}[server.current_round]
            restored, bias = resume()
            assert restored == last
            assert torch.equal(bias, trained[last])

    root = Path(Config().params["checkpoint_path"])
    assert len(list(root.glob("checkpoint_*.safetensors"))) == 3


def test_resumed_split_server_keeps_the_order_of_the_clients(
    temp_config, fake_datasource_cls
):
    from plato.servers.split_learning import Server

    temp_config.clients.update(per_round=1, total_clients=6)
    temp_config.trainer.rounds = 9
    temp_config.trainer.type = temp_config.algorithm.type = "split_learning"

    def start():
        server = Server(model=TwoLayers, datasource=fake_datasource_cls)
        server.configure()
        return server

    def turns(server, count):
        order = []
        for _ in range(count):
            order += server.choose_clients(list(range(1, 7)), 1)
            server.next_client = True
        return order

    server = start()
    served = turns(server, 2)
    server.current_round = 2
    server.save_to_checkpoint()
    expected = turns(server, 7)
    resumed = start()
    resumed._resume_from_checkpoint()
    assert turns(resumed, 7) == expected
    assert sorted(served + expected[:4]) == list(range(1, 7))


class Partition:
    """Eight samples in a new order for every pass."""

    def num_samples(self):
        return 8

    def get(self):
        return torch.utils.data.RandomSampler(range(8))


@pytest.mark.parametrize(
    "schedule,params,run_wide",
    [
        (None, {}, False),
        *(
            (*schedule, run_wide)
            for schedule in [
                ("CosineAnnealingLR", {}),
                ("StepLR", {"step_size": 1, "gamma": 0.5}),
                ("MultiStepLR", {"milestone_steps": "1ep,4ep", "gamma": 0.1}),
                ("LambdaLR", {"warmup_steps": "2ep"}),
            ]
            for run_wide in (False, True)
        ),
    ],
)
def test_split_training_equals_joint_training(
    temp_config, fake_datasource_cls, monkeypatch, schedule, params, run_wide
):
    """Two turns of three epochs, with a new optimizer for each turn."""
    from plato.servers.split_learning import Server

    config = temp_config
    config.clients.per_round = config.clients.total_clients = 1
    config.clients.iteration = 6
    config.server.do_test = False
    config.trainer.type = config.algorithm.type = "split_learning"
    # Each turn takes a round for every batch and one for the weights.
    config.trainer.update(rounds=14, batch_size=4, global_lr_scheduler=run_wide)
    config.parameters.optimizer.update(lr=0.2, momentum=0.9, weight_decay=0.01)
    config.parameters.learning_rate = params
    if schedule:
        config.trainer.lr_scheduler = schedule

    torch.manual_seed(5)
    joint = TwoLayers()
    models = [copy.deepcopy(joint) for _ in range(2)]
    server = Server(model=lambda: models[0], datasource=fake_datasource_cls)
    server.configure()
    monkeypatch.setattr(server.require_trainer(), "test", Mock(return_value=0.5))

    context = ClientContext()
    context.client_id = 1
    context.sampler = Partition()
    context.trainset = TensorDataset(torch.randn(8, 3), torch.arange(8) % 2)
    context.trainer = Trainer(model=models[1])
    context.trainer.set_client_id(1)
    context.algorithm = Algorithm(context.trainer)
    client = SplitLearningTrainingStrategy()
    client.setup(context)

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for server.current_round in range(1, 15):
        context.current_round = server.current_round
        client.load_payload(context, server.server_payload(context.client_id))
        report, payload = asyncio.run(client.train(context))
        report.processing_time = 0
        report.comm_time = 0
        if report.type == "features":
            samples = context.trainer.training_samples
            assert samples is not None
            batches.append(samples)
        server.updates = [SimpleNamespace(client_id=1, report=report, payload=payload)]
        asyncio.run(server._process_reports())

    # Rates of ordinary training, for three epochs in each of two rounds.
    clock = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.2)
    ordinary = {"epochs": 3, "rounds": 2, "global_lr_scheduler": run_wide}
    ordinary["lr_scheduler"] = schedule or "ConstantLR"
    scheduler = lr_schedulers.get(
        clock,
        lr_scheduler=ordinary["lr_scheduler"],
        lr_params=params if schedule else {"factor": 1.0},
        trainer_config=ordinary,
    )
    rates = []
    for _ in range(6 if run_wide else 3):
        rates.append(clock.param_groups[0]["lr"])
        clock.step()
        scheduler.step()

    assert len(batches) == 12
    for index, (inputs, labels) in enumerate(batches):
        if index % 6 == 0:
            optimizer = torch.optim.SGD(
                joint.parameters(), lr=0.2, momentum=0.9, weight_decay=0.01
            )
        optimizer.param_groups[0]["lr"] = rates[index // 2 % len(rates)]
        optimizer.zero_grad()
        nn.functional.cross_entropy(joint(inputs), labels).backward()
        optimizer.step()

    trained = server.require_algorithm().extract_weights()
    for name, expected in joint.state_dict().items():
        torch.testing.assert_close(trained[name], expected, rtol=1e-5, atol=1e-6)
