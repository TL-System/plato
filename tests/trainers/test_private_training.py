"""Client moves, retries and rejected runs with actual updates on two-row batches."""

import copy
import importlib
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import SequentialSampler, TensorDataset

from plato.algorithms import fedavg, fedavg_gan, fedavg_personalized
from plato.callbacks.trainer import TrainerCallback
from plato.config import Config
from plato.datasources import registry as datasources_registry
from plato.serialization.safetensor import deserialize_tree
from plato.trainers import gan
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies.algorithms import (
    APFLStepStrategy,
    APFLUpdateStrategy,
    DittoUpdateStrategy,
    FedALAUpdateStrategy,
    SCAFFOLDUpdateStrategy,
)
from plato.trainers.strategies.testing import DefaultTestingStrategy
from tests.integration.utils import build_minimal_config, configure_environment
from tests.trainers.test_private_rounds import Reject, private_files

LAYERS = ["fedper", "fedrep", "fedbabu", "lgfedavg"]
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
METHODS = [
    "optimizer",
    "apfl",
    "gan",
    "scaffold",
    "ditto",
    "fedala",
    *LAYERS,
    "fedscr",
    "hermes",
]


@pytest.fixture(autouse=True)
def training_only(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    monkeypatch.syspath_prepend(str(EXAMPLES / "personalized_fl/hermes"))
    monkeypatch.syspath_prepend(str(EXAMPLES / "model_pruning/fedscr"))
    monkeypatch.setattr(datasources_registry, "get", TwoRows)
    # Avoid downloading the FID evaluator for a training-only test.
    monkeypatch.setattr(gan, "GANTestingStrategy", DefaultTestingStrategy)


class TwoRows:
    def __init__(self, client_id):
        self.client_id = client_id

    def get_test_set(self):
        return TensorDataset(torch.eye(2) * self.client_id, torch.tensor([1, 0]))


class SeedBatch(TrainerCallback):
    """Give each visit the same GAN noise in the direct and spawned trainers."""

    def on_train_run_start(self, trainer, config, **kwargs):
        torch.manual_seed(10 * trainer.current_round + trainer.client_id)


class TinyGAN(nn.Module):
    nz = 2

    def __init__(self):
        super().__init__()
        self.generator = nn.Sequential(
            nn.Flatten(), nn.Linear(2, 2), nn.BatchNorm1d(2), nn.Tanh()
        )
        self.discriminator = nn.Sequential(
            nn.BatchNorm1d(2), nn.Linear(2, 1), nn.Sigmoid()
        )
        self.loss_criterion = nn.BCELoss()


def classifier():
    return nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))


def settings(method):
    config = build_minimal_config(rounds=4, total_clients=3, model_name="tiny")
    config["clients"]["random_seed"] = 7
    config["parameters"]["optimizer"].update(lr=0.2, momentum=0.9)
    if method == "optimizer":
        config["trainer"]["preserve_optimizer_state"] = True
    if method == "hermes":
        config["clients"].update(
            pruning_amount=0.25, pruning_target=0.5, accuracy_threshold=0.0
        )
    if method in LAYERS:
        local, shared = ("0", "1") if method == "lgfedavg" else ("1", "0")
        config["algorithm"].update(
            global_layer_names=[shared], local_layer_names=[local], local_epochs=1
        )
        config["trainer"]["epochs"] = 2
    if method == "gan":
        config["server"]["network_to_sync"] = "generator"
    return config


def build(method, callbacks=None):
    torch.manual_seed(17)
    if method == "gan":
        trainer = gan.Trainer(model=TinyGAN, callbacks=[SeedBatch, *(callbacks or [])])
        return trainer, fedavg_gan.Algorithm(trainer)
    if method in {"fedscr", "hermes"}:
        module = importlib.import_module(f"{method}_trainer")
        model = pruning_model(method)
        trainer = module.Trainer(model=model, callbacks=callbacks)
        return trainer, fedavg.Algorithm(trainer)
    if method in LAYERS:
        module = importlib.import_module(
            f"personalized_fl.{method}.{method}_trainer"
        )
        trainer = module.Trainer(model=classifier, callbacks=callbacks)
        return trainer, fedavg_personalized.Algorithm(trainer)
    if method == "optimizer":
        update = None
    elif method == "apfl":
        update = APFLUpdateStrategy(model_fn=classifier)
    elif method == "ditto":
        update = DittoUpdateStrategy(model_fn=classifier, personalization_epochs=1)
    elif method == "scaffold":
        update = SCAFFOLDUpdateStrategy()
    else:
        assert method == "fedala"
        update = FedALAUpdateStrategy(rand_percent=100, max_ala_epochs=2)
    trainer = ComposableTrainer(
        model=classifier,
        model_update_strategy=update,
        training_step_strategy=APFLStepStrategy() if method == "apfl" else None,
        callbacks=callbacks,
    )
    return trainer, fedavg.Algorithm(trainer)


def pruning_model(method):
    if method == "fedscr":
        return nn.Sequential(nn.Conv2d(1, 2, 1), nn.Flatten(), nn.Linear(4, 2))
    return nn.Sequential(nn.Linear(2, 4, bias=False), nn.Linear(4, 2, bias=False))


def visit(method, worker, client_id, round_id):
    trainer, algorithm = worker
    trainer.set_client_id(client_id)
    algorithm.set_client_id(client_id)
    # The client loads the payload before DefaultTrainingStrategy sets the round.
    torch.manual_seed(round_id)
    if method in {"hermes", "fedscr"}:
        algorithm.load_weights(pruning_model(method).state_dict())
    elif isinstance(algorithm, fedavg_gan.Algorithm):
        algorithm.load_weights((TinyGAN().generator.state_dict(), None))
    else:
        algorithm.load_weights(classifier().state_dict())
    trainer.current_round = round_id
    dataset = TwoRows(client_id).get_test_set()
    if method == "fedscr":
        x, y = dataset.tensors
        dataset = TensorDataset(x.reshape(2, 1, 1, 2), y)
    trainer.train(dataset, SequentialSampler(dataset))
    if isinstance(algorithm, fedavg_personalized.Algorithm):
        algorithm.save_local_layers()
    update = trainer.model_update_strategy
    store = trainer._private_state()
    assert store is not None
    return (
        algorithm.extract_weights(),
        copy.deepcopy(trainer.model.state_dict()),
        copy.deepcopy(update.get_worker_state(trainer.context)),
        deserialize_tree(store.path.read_bytes()),
    )


def schedule(method, tmp_path, *, reuse, spawn=False):
    """Compare identical broadcasts with one trainer per client or per slot."""
    config = settings(method)
    if spawn:
        config["trainer"]["max_concurrency"] = 1
    with configure_environment(config, runtime_root=tmp_path) as run:
        run.params["session_id"] = "reused" if reuse else "dedicated"
        workers = [build(method) for _ in range(2 if reuse else 3)]
        results = []
        for r, clients in enumerate([(1, 2), (2, 3), (3, 1), (1, 3)], 1):
            for slot, client in enumerate(clients):
                worker = workers[slot if reuse else client - 1]
                results.append(visit(method, worker, client, r))
        return results


@pytest.mark.parametrize("method", METHODS)
def test_clients_move_between_workers(method, tmp_path):
    expected = schedule(method, tmp_path, reuse=False)
    actual = schedule(method, tmp_path, reuse=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("method", METHODS)
def test_same_round_starts_from_the_same_state(method, tmp_path):
    with configure_environment(settings(method), runtime_root=tmp_path):
        worker = build(method)
        visit(method, worker, 1, 1)
        expected = visit(method, worker, 1, 3)
        for retry in (worker, build(method)):
            actual = visit(method, retry, 1, 3)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("method", METHODS)
def test_failed_run_preserves_accepted_bytes(method, tmp_path):
    with configure_environment(settings(method), runtime_root=tmp_path):
        visit(method, build(method), 1, 1)
        before = private_files(tmp_path)
        assert before
        with pytest.raises(OSError, match="rejected result"):
            visit(method, build(method, callbacks=[Reject]), 1, 3)
        assert private_files(tmp_path) == before


def test_fedala_adapts_the_head_with_a_frozen_encoder(tmp_path):
    with configure_environment(settings("fedala"), runtime_root=tmp_path):
        trainer, algorithm = build("fedala")
        trainer.set_client_id(1)
        trainer.model[0].requires_grad_(False)
        initial = copy.deepcopy(trainer.model.state_dict())
        dataset = TensorDataset(torch.eye(2), torch.tensor([1, 0]))
        for r in (1, 2):
            algorithm.load_weights(initial)
            trainer.current_round = r
            trainer.train(dataset, SequentialSampler(dataset))
        assert trainer.model_update_strategy.weights is not None
        assert trainer.model_update_strategy.start_phase is False
        torch.testing.assert_close(trainer.model[0].weight, initial["0.weight"])


@pytest.mark.parametrize("network", ["generator", "discriminator", "none", "both"])
def test_gan_restores_only_the_omitted_networks_before_hooks(network, tmp_path):
    seen = []

    class AtStart(TrainerCallback):
        def on_train_run_start(self, trainer, config, **kwargs):
            seen.append(copy.deepcopy(trainer.model.state_dict()))

    config = settings("gan")
    config["server"]["network_to_sync"] = network
    with configure_environment(config, runtime_root=tmp_path):
        trainer, algorithm = build("gan", [AtStart])
        initial = copy.deepcopy(trainer.model.state_dict())
        dataset = TensorDataset(torch.eye(2), torch.tensor([1, 0]))
        names = ("generator", "discriminator")
        first = {}
        for client, r in [(1, 1), (2, 2), (1, 3)]:
            trainer.set_client_id(client)
            algorithm.set_client_id(client)
            incoming = TinyGAN()
            algorithm.load_weights(
                tuple(
                    getattr(incoming, name).state_dict()
                    if network in ("both", name)
                    else None
                    for name in names
                )
            )
            trainer.current_round = r
            trainer.train(dataset, SequentialSampler(dataset))
            expected = dict(incoming.state_dict())
            for key in expected:
                if network not in ("both", key.split(".")[0]):
                    expected[key] = initial[key] if r < 3 else first[key]
            torch.testing.assert_close(seen[-1], expected, rtol=0, atol=0)
            if r == 1:
                first = copy.deepcopy(trainer.model.state_dict())
                assert all(weights for weights in algorithm.extract_weights())
        assert bool(private_files(tmp_path)) == (network != "both")


def test_fedscr_releases_a_withheld_update_once(tmp_path):
    config = settings("fedscr")
    config["clients"]["update_threshold"] = 100
    with configure_environment(config, runtime_root=tmp_path):
        first = build("fedscr")
        upload, _, saved, _ = visit("fedscr", first, 1, 1)
        assert not upload["0.weight"].count_nonzero()
        residual = torch.as_tensor(saved["0.weight"])
        assert residual.count_nonzero()

        # A zero-rate step makes the only change the withheld first update.
        Config().parameters.optimizer.lr = 0.0
        for r in (2, 3):
            worker = build("fedscr")
            worker[0].update_threshold = 0
            upload, _, saved, _ = visit("fedscr", worker, 1, r)
            expected = residual if r == 2 else torch.zeros_like(residual)
            torch.testing.assert_close(upload["0.weight"], expected, atol=0, rtol=0)
            assert not torch.as_tensor(saved["0.weight"]).count_nonzero()
