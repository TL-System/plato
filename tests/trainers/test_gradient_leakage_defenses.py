"""Each gradient leakage defense must change what is shared and trained with."""

import importlib
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset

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
    # Other examples also have a top-level "utils", loaded or on the path. It would
    # hide this example's folder of that name, which has no __init__.py.
    others = str(EXAMPLE.parent)
    path = [entry for entry in sys.path if not entry.startswith(others)]
    monkeypatch.setattr(sys, "path", [str(EXAMPLE), *path])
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
