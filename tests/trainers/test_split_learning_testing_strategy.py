"""Tests for the split learning testing strategy."""

import asyncio
import copy
import pickle

import torch
from torch.utils.data import TensorDataset

from plato.algorithms.split_learning import Algorithm
from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.split_learning import SplitLearningTrainingStrategy
from plato.datasources import feature
from plato.samplers import all_inclusive
from plato.trainers.split_learning import SplitLearningTestingStrategy, Trainer
from plato.trainers.strategies.base import TrainingContext
from tests.integration.utils import build_minimal_config, configure_environment


class DummySampler:
    """Sampler that exposes a `get` method returning a PyTorch sampler."""

    def __init__(self, dataset):
        self.dataset = dataset

    def get(self):
        return torch.utils.data.SequentialSampler(self.dataset)


def test_split_learning_testing_strategy_accepts_custom_sampler():
    """Ensure the testing strategy consumes samplers exposing `get`."""
    num_samples, num_features, num_classes = 6, 4, 3
    features = torch.randn(num_samples, num_features)
    labels = torch.randint(0, num_classes, (num_samples,))
    dataset = TensorDataset(features, labels)
    sampler = DummySampler(dataset)

    strategy = SplitLearningTestingStrategy()
    model = torch.nn.Linear(num_features, num_classes)

    context = TrainingContext()
    context.device = torch.device("cpu")

    config = {"batch_size": 2}

    accuracy = strategy.test_model(model, config, dataset, sampler, context)

    assert isinstance(accuracy, float)
    assert 0.0 <= accuracy <= 1.0


def test_fresh_public_split_evaluation_and_empty_partition(tmp_path):
    """Evaluation does not depend on installing a training-only callback."""
    config = build_minimal_config(trainer_type="split_learning")
    config["trainer"]["batch_size"] = 2
    with configure_environment(config, runtime_root=tmp_path):
        model = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))
        trainer = Trainer(model=model)
        trainer.device = "cpu"
        trainer.context.device = torch.device("cpu")
        assert trainer.model is not None
        dataset = TensorDataset(torch.eye(2), torch.tensor([0, 1]))
        assert trainer.test(dataset) == 1.0
        empty = TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long))
        assert trainer.test(empty) == 0.0


class SplitModel(torch.nn.Module):
    layers = ["stem", "block", "head"]
    cut_layer = "block"

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
        self.block = torch.nn.Sequential(torch.nn.Linear(2, 2))
        self.head = torch.nn.Linear(2, 2)

    def forward_to(self, inputs):
        return self.block(self.stem(inputs))

    def forward_from(self, inputs):
        return self.head(inputs)

    def forward(self, inputs):
        return self.head(self.forward_to(inputs))


def test_split_features_use_training_statistics_and_send_labels(tmp_path):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        model = SplitModel()
        trainer = Trainer(model=model)
        trainer.set_client_id(1)
        features = Algorithm(trainer)
        samples = TensorDataset(torch.eye(2), torch.tensor([1, 0]))
        expected = copy.deepcopy(model).forward_to(samples.tensors[0])
        batch, _ = features.extract_features(samples, range(2))
        activations, labels = batch[0]
        torch.testing.assert_close(labels, samples.tensors[1])
        torch.testing.assert_close(activations, expected)
        assert not activations.requires_grad
        saved, _ = trainer.retrieve_train_samples()
        assert len(saved) == 2


def test_split_prompts_isolate_client_momentum_with_custom_weight_loading(tmp_path):
    class CustomAlgorithm(Algorithm):
        def load_weights(self, weights):
            self.require_model().load_state_dict(weights)

    config = build_minimal_config()
    config["parameters"]["optimizer"].update(lr=0.1, momentum=0.9)
    config["clients"]["iteration"] = 2
    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(1)
        model = SplitModel()
        references = {i: copy.deepcopy(model) for i in (1, 2)}
        context = ClientContext()
        context.trainer = Trainer(model=model)
        context.algorithm = CustomAlgorithm(context.trainer)
        context.trainset = TensorDataset(torch.eye(2), torch.tensor([0, 1]))
        strategy = SplitLearningTrainingStrategy()
        strategy.setup(context)

        def receive(payload):
            strategy.load_payload(context, payload)
            return asyncio.run(strategy.train(context))

        for client_id in (1, 2, 1):
            context.client_id = client_id
            context.trainer.set_client_id(client_id)
            context.algorithm.set_client_id(client_id)
            receive((None, "prompt"))
            assert context.trainer.optimizer is None

            reference = references[client_id]
            optimizer = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.9)
            for _ in range(2):
                gradients = client_id * torch.tensor([[1.0, 2.0], [3.0, 4.0]])
                receive(([gradients], "gradients"))
                optimizer.zero_grad()
                reference.forward_to(context.trainset.tensors[0]).backward(gradients)
                optimizer.step()
            torch.testing.assert_close(model.state_dict(), reference.state_dict())


def test_split_gradients_return_in_the_sent_sample_order(tmp_path):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        torch.manual_seed(1)
        model = SplitModel()
        trainer = Trainer(model=model)
        activations = torch.eye(2, requires_grad=True)
        labels = torch.tensor([1, 0])
        loss = torch.nn.functional.cross_entropy(
            model.forward_from(activations), labels
        )
        expected = torch.autograd.grad(loss, activations)[0]

        batch = feature.DataSource([(activations.detach(), labels)])
        Algorithm(trainer).train(batch, all_inclusive.Sampler(batch))
        torch.testing.assert_close(trainer.cut_layer_grad[0], expected)
        assert not trainer.cut_layer_grad[0].requires_grad
        trainer.start_turn(3, 2)
        assert trainer.cut_layer_grad == []


def test_split_server_can_test_in_another_process_after_training(tmp_path):
    """With `max_concurrency`, the server's trainer moves to a test process."""
    config = build_minimal_config()
    config["trainer"]["lr_scheduler"] = "LambdaLR"
    config["parameters"]["learning_rate"] = {"warmup_steps": "2ep"}
    with configure_environment(config, runtime_root=tmp_path):
        trainer = Trainer(model=SplitModel())
        batch = feature.DataSource([(torch.eye(2), torch.tensor([1, 0]))])
        trainer.start_turn(1, 2)
        Algorithm(trainer).train(batch, all_inclusive.Sampler(batch))
        assert pickle.loads(pickle.dumps(trainer)).lr_scheduler is None


def test_split_assembly_includes_nested_cut_parameters_and_buffers(tmp_path):
    with configure_environment(build_minimal_config(), runtime_root=tmp_path):
        model = SplitModel()
        server = Algorithm(Trainer(model=model))
        client = {key: torch.full_like(v, 7) for key, v in model.state_dict().items()}
        original = server.extract_weights()
        server.update_weights_before_cut(client)
        for key, actual in model.state_dict().items():
            expected = original if key.startswith("head.") else client
            torch.testing.assert_close(actual, expected[key])
