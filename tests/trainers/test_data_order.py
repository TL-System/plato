"""Every round reads the same samples of a client in a new, seeded order."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import TensorDataset

from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.defaults import DefaultTrainingStrategy
from plato.clients.strategies.split_learning import SplitLearningTrainingStrategy
from plato.config import Config
from plato.samplers import registry
from plato.servers import fedavg_cs
from plato.trainers.composable import ComposableTrainer
from plato.trainers.split_learning import Trainer as SplitTrainer


class Data(TensorDataset):
    """Eighty samples of four classes that record when training reads them."""

    def __init__(self):
        self.targets = torch.arange(80) % 4
        super().__init__(torch.eye(80, 3), self.targets)
        self.read = []

    def __getitem__(self, index):
        self.read.append(int(index))
        return super().__getitem__(index)


class Source:
    def __init__(self):
        self.data = Data()

    def get_train_set(self):
        return self.data

    def targets(self):
        return self.data.targets.tolist()

    def classes(self):
        return list(range(4))


def make_trainer(client_id=1):
    trainer = ComposableTrainer(model=lambda: torch.nn.Linear(3, 4))
    trainer.set_client_id(client_id)
    return trainer


def read_order(trainer, name, current_round, client_id=1, global_round=0):
    """Train one round and return the order in each epoch."""
    source = Source()
    trainer.current_round = current_round
    trainer.current_global_round = global_round
    sampler = registry.get(source, client_id, sampler_type=name)
    trainer.train(source.data, sampler)
    half = len(source.data.read) // 2
    assert half == sampler.num_samples()
    return source.data.read[:half], source.data.read[half:]


@pytest.fixture
def settings(temp_config):
    Config().trainer.epochs = 2
    Config().algorithm.total_silos = 2
    Config().data.update(
        partition_size=16,
        min_partition_size=16,
        per_client_classes_size=2,
        anchor_classes=[0, 1],
        keep_anchor_classes_size=1,
        consistent_clients=[0],
        non_iid_clients=1,
    )


@pytest.mark.parametrize("name", list(registry.registered_samplers))
def test_each_round_has_its_own_order_of_the_same_samples(settings, name):
    trainer = make_trainer()
    rounds = [read_order(trainer, name, current_round) for current_round in (1, 2, 3)]

    epochs = [tuple(epoch) for orders in rounds for epoch in orders]
    assert len(set(epochs)) == 6
    # Compare lists: some samplers repeat a sample.
    assert len({tuple(sorted(epoch)) for epoch in epochs}) == 1

    # Another worker, or the same one after a restart, has not seen round 1 or 2.
    assert read_order(make_trainer(), name, 3) == rounds[2]


def test_order_depends_on_the_seed_and_the_round_of_the_central_server(settings):
    orders = [
        read_order(make_trainer(), "iid", 1, global_round=global_round)[0]
        for global_round in (0, 1, 2)
    ]
    assert len({tuple(order) for order in orders}) == 3
    Config().data.random_seed = 2
    assert read_order(make_trainer(), "iid", 1)[0] not in orders


def test_clients_of_an_edge_server_learn_its_global_round(settings):
    Config().algorithm.update(cross_silo=True, local_rounds=2)
    Config().args.id, Config().args.port = 3, 8001
    server = fedavg_cs.Server()
    server.current_global_round = 5
    response = server.customize_server_response({"current_round": 1}, client_id=1)
    assert response["current_global_round"] == 5

    context = ClientContext()
    context.current_round = 1
    context.current_global_round = response["current_global_round"]
    context.trainer = SimpleNamespace(
        current_round=0, model=None, train=Mock(return_value=0.0)
    )
    context.algorithm = Mock()
    context.sampler = Mock(num_samples=Mock(return_value=1))
    asyncio.run(DefaultTrainingStrategy().train(context))
    assert context.trainer.current_global_round == 5


def test_each_turn_of_split_learning_has_its_own_order(settings):
    def turns(*rounds):
        """Return the batches that one worker draws for client 1."""
        strategy = SplitLearningTrainingStrategy()
        context = ClientContext()
        context.client_id = 1
        context.algorithm = Mock()
        context.trainer = Mock(spec=SplitTrainer)
        context.sampler = registry.get(Source(), 1)
        context.algorithm.extract_features = lambda _, sampler: (list(sampler), 0.0)
        strategy.setup(context)
        batches = []
        for context.current_round in rounds:
            strategy.load_payload(context, (None, "prompt"))
            batches.append(tuple(asyncio.run(strategy.train(context))[1]))
        return batches

    first, second = turns(1, 4)
    assert first != second and sorted(first) == sorted(second)
    # The order does not depend on the turns that this worker has seen.
    assert turns(4) == [second]
