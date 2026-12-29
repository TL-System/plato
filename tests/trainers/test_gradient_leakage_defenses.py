"""Each gradient leakage defense must change what is shared and trained with."""

import importlib
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset

from plato.config import Config
from tests.integration.utils import build_minimal_config, configure_environment

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/gradient_leakage_attacks"
LEARNING_RATE = 0.1
DEVICES = ["cpu"] + ["mps"] * torch.backends.mps.is_available()


class Images(Dataset):
    """Twenty random images with integer labels, as torchvision's datasets have."""

    classes = list(range(10))

    def __init__(self):
        self.images = torch.rand(20, 1, 28, 28)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], index % 10


@pytest.fixture
def algorithm(tmp_path, monkeypatch):
    """Set up the example's configuration and import path; return its settings."""
    config = build_minimal_config()
    config["algorithm"].update(
        beta=0,
        phi=40,
        prune_base=80,
        noise_base=0.8,
        slices_num=10,
        perturb_slices_num=5,
        scale=0.01,
        threshold=50,
        prune_pct=80,
        epsilon=0.1,
        share_gradients=True,
    )
    config["data"].update(datasource="MNIST", partition_size=4)
    config["trainer"].update(model_name="lenet", epochs=1, batch_size=2)
    config["parameters"] = {
        "model": {"num_classes": 10},
        "optimizer": {"lr": LEARNING_RATE},
    }
    monkeypatch.syspath_prepend(str(EXAMPLE))
    # Other examples also have a top-level "utils", which can still be loaded.
    for name in list(sys.modules):
        if name.split(".")[0] in ("defense", "nn", "utils"):
            monkeypatch.delitem(sys.modules, name)
    before = set(sys.modules)
    with configure_environment(config, runtime_root=tmp_path) as run:
        monkeypatch.setattr("defense.GradDefense.dataloader.DEFAULT_NUM_WORKERS", 0)
        yield run.algorithm
    for name in set(sys.modules) - before:
        if str(EXAMPLE) in str(getattr(sys.modules[name], "__file__", "")):
            del sys.modules[name]


def train(device):
    """Take two local steps; return the applied and the shared gradients."""
    model = importlib.import_module("dlg_model").get()
    torch.manual_seed(0)
    trainer = importlib.import_module("dlg_trainer").Trainer(model=model)
    trainer.device = trainer.context.device = device
    trainer.set_client_id(1)
    before = [weight.detach().clone() for weight in trainer.model.parameters()]
    trainer.train_model({"epochs": 1, "batch_size": 2}, Images(), range(4))
    after = [weight.detach().cpu() for weight in trainer.model.parameters()]
    assert {weight.dtype for weight in after} == {torch.float32}
    applied = [(old - new) / LEARNING_RATE for old, new in zip(before, after)]
    return applied, [gradient.cpu() for gradient in trainer.target_grad]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("defense", "clip"),
    [
        ("GC", False),
        ("DP", False),
        ("Soteria", False),
        ("GradDefense", False),
        ("GradDefense", True),
        ("Outpost", False),
    ],
)
def test_defense_changes_the_shared_and_the_applied_gradient(
    algorithm, defense, clip, device
):
    algorithm.defense = "no"
    _, undefended = train(device)
    algorithm.defense, algorithm.clip = defense, clip
    applied, shared = train(device)
    # The shared gradient is the mean of the two that updated the model.
    for update, gradient in zip(applied, shared, strict=True):
        torch.testing.assert_close(update / 2, gradient, atol=1e-5, rtol=1e-3)
    difference = sum((a - b).abs().sum() for a, b in zip(shared, undefended))
    assert difference > 0.01 * sum(gradient.abs().sum() for gradient in undefended)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [None, 3])
def test_outpost_prunes_and_adds_noise_where_the_risk_is(algorithm, seed, device):
    outpost = importlib.import_module("defense.Outpost.perturb")
    algorithm.phi = algorithm.prune_base = 50
    if seed is not None:
        algorithm.noise_random_seed = seed
    torch.manual_seed(3)
    noise = torch.normal(0, 0.5 * algorithm.noise_base, (2, 2))
    torch.manual_seed(3 if seed is None else 4)
    gradient = torch.tensor([[1.0, 10.0], [-2.0, 20.0]], device=device)
    (perturbed,) = outpost.noise([gradient], [0.5])
    # The small first column is pruned; only the second one has high information.
    expected = torch.tensor([[0.0, 10.0], [0.0, 20.0]])
    expected[:, 1] += noise[:, 1]
    assert perturbed.device.type == device
    torch.testing.assert_close(perturbed.cpu(), expected)


def make_trainer():
    """Build the trainer in the way the server and every client do."""
    model = importlib.import_module("dlg_model").get()
    return importlib.import_module("dlg_trainer").Trainer(model=model)


@pytest.mark.parametrize("name", ["resnet_20", "resnet_x"])
def test_unknown_resnet_lists_the_examples_models(algorithm, name):
    model = importlib.import_module("dlg_model")
    with pytest.raises(ValueError, match=rf"{name}.*resnet_18.*resnet_32.*resnet_152"):
        model.get(name)


def test_an_unknown_defense_stops_the_run(algorithm):
    algorithm.defense = "Outposts"
    with pytest.raises(ValueError, match="one of no, Outpost, .* not 'Outposts'"):
        make_trainer()


@pytest.mark.parametrize(
    ("defense", "target_eval", "model_name", "refused"),
    [
        ("DP", False, "resnet_18", True),
        ("DP", True, "resnet_18", False),
        ("no", False, "resnet_18", False),
        ("DP", False, "lenet", False),
    ],
)
def test_a_defense_needs_protected_batch_statistics(
    algorithm, defense, target_eval, model_name, refused
):
    algorithm.defense, algorithm.target_eval = defense, target_eval
    Config().trainer.model_name = model_name
    if refused:
        with pytest.raises(ValueError, match="target_eval = true"):
            make_trainer()
    else:
        make_trainer()


@pytest.mark.parametrize(
    ("dataset", "shape"),
    [("MNIST", (1, 28, 28)), ("FashionMNIST", (1, 28, 28)), ("CIFAR100", (3, 32, 32))],
)
def test_lenet_fits_the_torchvision_dataset(algorithm, dataset, shape):
    data = Config().data
    data.datasource, data.dataset_name = "Torchvision", dataset
    model = importlib.import_module("dlg_model").get()()
    assert model(torch.zeros(2, *shape)).shape == (2, 10)


def test_lenet_reads_the_class_count_at_construction(algorithm):
    model = importlib.import_module("dlg_model").get()
    batch = torch.zeros(2, 1, 28, 28)
    assert model()(batch).shape == (2, 10)
    Config().data.datasource = "EMNIST"
    Config().parameters.model.num_classes = 47
    assert model()(batch).shape == (2, 47)
    assert model(num_classes=3)(batch).shape == (2, 3)


@pytest.mark.parametrize("defense", ["Outpost", "GradDefense", "GC", "DP"])
def test_a_defended_model_keeps_its_batch_statistics(algorithm, defense):
    algorithm.defense, algorithm.target_eval, algorithm.clip = defense, True, True
    trainer = importlib.import_module("dlg_trainer").Trainer(
        model=lambda: torch.nn.Sequential(
            torch.nn.Conv2d(1, 4, kernel_size=5, stride=4),
            torch.nn.BatchNorm2d(4),
            torch.nn.Sigmoid(),
            torch.nn.Flatten(),
            torch.nn.Linear(144, 10),
        )
    )
    trainer.set_client_id(1)
    before = {name: value.clone() for name, value in trainer.model.named_buffers()}
    trainer.train_model({"epochs": 1, "batch_size": 2}, Images(), range(4))
    after = dict(trainer.model.named_buffers())
    assert before and all(torch.equal(before[name], after[name]) for name in before)
