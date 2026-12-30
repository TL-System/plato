"""Behavioural tests for key model implementations."""

import importlib
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from plato.config import TomlConfigLoader
from plato.models import cnn_encoder, lenet5, multilayer, registry, resnet
from tests.integration.utils import configure_environment

ROOT = Path(__file__).resolve().parents[2]
FEDPROX = ROOT / "examples/customized_client_training/fedprox"


@pytest.mark.parametrize("name", ["lenet5", "resnet_18", "vgg_16"])
def test_classifier_accepts_an_empty_poisson_batch(temp_config, name):
    model = registry.get(model_name=name)
    shape = (1, 28, 28) if name == "lenet5" else (3, 32, 32)
    assert model(torch.empty(0, *shape)).shape == (0, 10)


@pytest.mark.parametrize("name", ["lenet5", "resnet_18", "resnet_50", "vgg_16"])
def test_moon_predicts_from_the_projection(temp_config, monkeypatch, name):
    monkeypatch.syspath_prepend(str(ROOT / "examples/server_aggregation/moon"))
    temp_config.trainer.model_name = name
    factory = importlib.import_module("moon_model_factory")
    torch.manual_seed(1)
    model = factory.resolve_moon_model()(num_classes=7, projection_dim=16).eval()
    shape = (1, 28, 28) if name == "lenet5" else (3, 32, 32)
    batch = torch.randn(2, *shape)
    _, projection, logits = model.forward_with_projection(batch)
    assert projection.shape == (2, 16)
    assert logits.shape == (2, 7)
    torch.testing.assert_close(model(batch), logits)
    gradient = torch.autograd.grad(logits.sum(), projection)[0]
    assert torch.count_nonzero(gradient) > 0


@pytest.mark.parametrize(
    "path, shape, classes",
    [
        *[
            (path, (3, 299, 299), 200)
            for path in sorted((ROOT / "configs/TinyImageNet").glob("fedavg_*.toml"))
        ],
        (ROOT / "configs/CIFAR10/fedavg_resnet18_torchvision.toml", (3, 32, 32), 10),
        (ROOT / "examples/async/fedasync/fedasync_MNIST_lenet5.toml", (1, 28, 28), 10),
        (FEDPROX / "fedprox_MNIST_lenet5.toml", (1, 28, 28), 10),
        (FEDPROX / "fedprox_EMNIST_lenet5.toml", (1, 28, 28), 47),
    ],
    ids=lambda value: value.stem if isinstance(value, Path) else None,
)
def test_shipped_classifier_matches_dataset(path, shape, classes):
    with configure_environment(TomlConfigLoader(path).load()), torch.no_grad():
        model = registry.get().eval()
        assert model(torch.zeros(1, *shape)).shape == (1, classes)


@pytest.mark.parametrize(
    "datasource, dataset_name",
    [
        ("CIFAR10", None),
        ("CIFAR100", "ImageNet"),
        ("Torchvision", "CIFAR10"),
        ("Torchvision", "cifar100"),
    ],
)
def test_cifar_encoder_preserves_image_size(temp_config, datasource, dataset_name):
    temp_config.data.datasource = datasource
    if dataset_name:
        temp_config.data.dataset_name = dataset_name
    encoder = cnn_encoder.Model.get("resnet_18")
    assert isinstance(encoder.conv1, torch.nn.Conv2d)
    assert isinstance(encoder.maxpool, torch.nn.Identity)
    images = torch.zeros(1, 3, 32, 32)
    assert encoder.conv1(images).shape == (1, 64, 32, 32)


def test_imagenet_encoder_keeps_standard_downsampling(temp_config):
    temp_config.data.update(datasource="Torchvision", dataset_name="ImageNet")
    encoder = cnn_encoder.Model.get("resnet_50")
    assert isinstance(encoder.conv1, torch.nn.Conv2d)
    assert encoder.conv1.kernel_size == (7, 7)
    assert encoder.conv1.stride == (2, 2)
    assert isinstance(encoder.maxpool, torch.nn.MaxPool2d)
    with torch.no_grad():
        assert encoder.eval()(torch.zeros(1, 3, 224, 224)).shape == (1, 2048)


def test_encoder_override_precedence(temp_config):
    temp_config.data.update(datasource="Torchvision", dataset_name="ImageNet")
    temp_config.parameters.encoder = {"datasource": "CIFAR10"}
    configured = cnn_encoder.Model.get("resnet_18")
    explicit = cnn_encoder.Model.get("resnet_18", datasource="ImageNet")
    assert isinstance(configured.maxpool, torch.nn.Identity)
    assert isinstance(explicit.maxpool, torch.nn.MaxPool2d)

    temp_config.parameters.encoder = None  # `null = true` clears an inherited table.
    cleared = cnn_encoder.Model.get("resnet_18")
    assert isinstance(cleared.maxpool, torch.nn.MaxPool2d)


def test_lenet5_forward_produces_log_probs():
    """The full LeNet-5 forward pass should emit log-probabilities per class."""
    model = lenet5.Model(num_classes=10)
    model.eval()
    batch = torch.randn(2, 1, 28, 28)

    outputs = model(batch)

    assert outputs.shape == (2, 10)
    probs = outputs.exp().sum(dim=1)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-5)


def test_lenet5_split_forward_matches_full():
    """Server-side forward after the cut layer should agree with the full model."""
    torch.manual_seed(0)
    full_model = lenet5.Model()

    client_model = lenet5.Model(cut_layer="relu1")
    client_model.load_state_dict(full_model.state_dict())

    server_model = lenet5.Model(cut_layer="relu1")
    server_model.load_state_dict(full_model.state_dict())
    server_model.train()

    batch = torch.randn(4, 1, 28, 28)
    cut_activations = client_model.forward_to(batch)

    split_outputs = server_model.forward(cut_activations)
    full_outputs = full_model(batch)

    assert torch.allclose(split_outputs, full_outputs, atol=1e-6)


@pytest.mark.parametrize("name", ["resnet_13", "resnet_20", "resnet_x"])
def test_resnet_rejects_unknown_variant(name):
    """The ResNet factory should validate the requested variant name."""
    with pytest.raises(ValueError, match=rf"{name}.*resnet_18.*resnet_152") as error:
        resnet.Model.get(model_name=name)
    assert "resnet_32" not in str(error.value)


def test_resnet_split_roundtrip_matches_full():
    """Forward-to/from roundtrip should reproduce the full forward output."""
    torch.manual_seed(0)
    model = resnet.Model.get(model_name="resnet_18", num_classes=7, cut_layer="layer2")
    model.eval()

    batch = torch.randn(3, 3, 32, 32)
    cut_activations = model.forward_to(batch)
    split_outputs = model.forward_from(cut_activations)
    full_outputs = model.forward(batch)

    assert split_outputs.shape == (3, 7)
    assert torch.allclose(split_outputs, full_outputs, atol=1e-6)


@pytest.mark.parametrize("name", ["lenet5", "multilayer", "resnet_18"])
@torch.no_grad()
def test_split_uses_replaced_layers_on_both_sides_of_every_cut(name):
    torch.manual_seed(19)
    if name == "lenet5":
        model = lenet5.Model()
        model.conv1 = torch.nn.Conv2d(2, 6, 5, padding=2)
        model.fc5 = torch.nn.Linear(84, 7)
        inputs = torch.randn(2, 2, 28, 28)
    elif name == "multilayer":
        model = multilayer.Model()
        model.fc1 = torch.nn.Sequential(torch.nn.Linear(3, 1024))
        model.fc5 = torch.nn.Linear(128, 7)
        inputs = torch.randn(2, 3)
    else:
        model = resnet.Model.get("resnet_18", num_classes=7)
        assert model is not None
        model.conv1 = torch.nn.Conv2d(1, 64, 3, padding=1)
        model.layer4 = torch.nn.Sequential(model.layer4, torch.nn.Tanh())
        inputs = torch.randn(2, 1, 32, 32)

    model.eval()
    expected = model(inputs)
    assert expected.shape == (2, 7)
    for cut in model.layers:
        if isinstance(model, multilayer.Model):
            actual = model.forward_from(model.forward_to(inputs, cut), cut)
        else:
            model.cut_layer = cut
            actual = model.forward_from(model.forward_to(inputs))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_installed_torchvision_training_has_no_hub_activity(temp_config, monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: pytest.fail("Hub load"))
    monkeypatch.setattr(
        torch.hub, "load_state_dict_from_url", lambda *a, **kw: pytest.fail("download")
    )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        model = registry.get(
            model_type="torchvision",
            model_name="resnet18",
            model_params={"weights": None, "num_classes": 7},
        )
        before = model.fc.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss = F.cross_entropy(model(torch.randn(2, 3, 32, 32)), torch.tensor([0, 1]))
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        assert not torch.equal(before, model.fc.weight)
    finally:
        torch.set_num_threads(threads)


def test_independent_torchvision_mobilenet_backward() -> None:
    from torchvision.models import mobilenet_v3_small

    model = mobilenet_v3_small(weights=None)
    model.eval()
    outputs = model(torch.zeros(2, 3, 32, 32))
    loss = outputs.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
