"""Tests for the model registry helpers."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch.nn as nn

from plato.models import registry as models_registry
from plato.models import torchvision
from plato.utils.retired_backends import raise_if_retired


def test_model_registry_instantiates_configured_model(monkeypatch):
    """The registry should build the model described in the configuration."""

    dummy_config = SimpleNamespace(
        trainer=SimpleNamespace(model_name="lenet5", model_type="lenet5"),
        parameters=SimpleNamespace(model=SimpleNamespace(_asdict=lambda: {})),
    )

    monkeypatch.setattr(models_registry, "Config", lambda: dummy_config)

    model = models_registry.get()

    assert isinstance(model, nn.Module)
    assert hasattr(model, "forward")


def test_model_registry_passes_kwargs_to_registered_model(temp_config, monkeypatch):
    """Explicit kwargs should be forwarded into the registered model constructor."""

    captured = {}

    class DummyModel(nn.Module):
        def __init__(self, alpha, **unused_kwargs):
            super().__init__()
            captured["alpha"] = alpha

    monkeypatch.setitem(models_registry.registered_models, "dummy", DummyModel)

    model = models_registry.get(model_type="dummy", model_params={"alpha": 0.3})

    assert isinstance(model, DummyModel)
    assert captured["alpha"] == 0.3


def test_model_registry_derives_type_from_model_name(temp_config, monkeypatch):
    """Model type should fall back to the prefix in the configured model name."""

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()

    monkeypatch.setitem(models_registry.registered_models, "derived", DummyModel)

    model = models_registry.get(model_name="derived_custom_variant")

    assert isinstance(model, DummyModel)


def test_model_registry_invokes_factory_getter(temp_config, monkeypatch):
    """Registered factories should be called via their get method."""

    sentinel = object()

    class DummyFactory:
        called_with = {}

        @staticmethod
        def get(model_name, **kwargs):
            DummyFactory.called_with = {"model_name": model_name, "kwargs": kwargs}
            return sentinel

    monkeypatch.setitem(models_registry.registered_factories, "factory", DummyFactory)

    built = models_registry.get(
        model_type="factory",
        model_name="factory_model",
        model_params={"hidden": 128},
    )

    assert built is sentinel
    assert DummyFactory.called_with == {
        "model_name": "factory_model",
        "kwargs": {"hidden": 128},
    }


def test_model_registry_raises_for_unknown_model(temp_config):
    """An informative error should be raised when the model type is missing."""

    with pytest.raises(ValueError):
        models_registry.get(model_type="missing_model")


@pytest.mark.parametrize("model_type", ["nanochat", "smolvla"])
def test_retired_model_selection_fails_with_archive_guidance(temp_config, model_type):
    with pytest.raises(ValueError, match="retired.*examples/archived/#"):
        models_registry.get(model_type=model_type, model_name=model_type)


def test_retired_torch_hub_fails_before_factory(temp_config, monkeypatch):
    monkeypatch.setattr(
        torchvision.Model, "get", lambda **kw: pytest.fail("factory invoked")
    )
    with pytest.raises(ValueError, match="retired.*examples/archived/#torch-hub"):
        models_registry.get(model_type="torch_hub", model_name="resnet18")
    assert importlib.util.find_spec("plato.models.torch_hub") is None


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"pretrained": False}, {"weights": None}),
        ({"pretrained": True}, {"weights": "DEFAULT"}),
        ({"pretrained": True, "weights": None}, {"weights": None}),
        ({"weights": None, "num_classes": 7}, {"weights": None, "num_classes": 7}),
    ],
)
def test_installed_factory_preserves_weights_and_options(
    monkeypatch, options, expected
):
    sentinel = object()
    calls = []

    def factory(name, **kwargs):
        calls.append((name, kwargs))
        return sentinel

    monkeypatch.setattr(torchvision.models, "get_model", factory)
    assert torchvision.Model.get("resnet18", **options) is sentinel
    assert calls == [("resnet18", expected)]


@pytest.mark.parametrize("name", ["google@vit-base-patch16-224", "deepvit", "t2tvit14"])
def test_retired_category_fails_before_factory_activity(
    temp_config: Any, monkeypatch: Any, name: str
) -> None:
    def forbidden(**kwargs: Any) -> None:
        pytest.fail("Retired category reached another factory.")

    monkeypatch.setattr(models_registry.huggingface.Model, "get", forbidden)
    monkeypatch.setattr(models_registry.torchvision.Model, "get", forbidden)
    with pytest.raises(ValueError, match="retired.*examples/archived/#legacy-vit"):
        models_registry.get(model_type="vit", model_name=name)
    with pytest.raises(ValueError, match="No such model: unknown_model"):
        models_registry.get(model_type="unknown", model_name="unknown_model")


@pytest.mark.parametrize("name", ["vit_b_16", "mobilenet_v3_small"])
def test_generic_torchvision_category_still_delegates(
    temp_config: Any, monkeypatch: Any, name: str
) -> None:
    calls = []
    sentinel = object()

    def factory(**kwargs: Any) -> object:
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(models_registry.torchvision.Model, "get", factory)
    assert models_registry.get(model_type="torchvision", model_name=name) is sentinel
    assert calls == [{"model_name": name}]
    raise_if_retired("vit", category="datasource")
    raise_if_retired("vit", category="trainer")


def test_independent_huggingface_category_delegates(
    temp_config: Any, monkeypatch: Any
) -> None:
    sentinel = object()
    calls = []

    def factory(**kwargs: Any) -> object:
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(models_registry.huggingface.Model, "get", factory)
    assert (
        models_registry.get(
            model_type="huggingface", model_name="google@vit-base-patch16-224"
        )
        is sentinel
    )
    assert calls == [{"model_name": "google@vit-base-patch16-224"}]


@pytest.mark.parametrize("name", ["vit", "dvit", "t2tvit"])
def test_retired_runtime_modules_absent(name: str) -> None:
    assert importlib.util.find_spec("plato.models." + name) is None


def test_registry_imports_in_fresh_process_without_submodules() -> None:
    repository = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import plato.models.registry"],
        cwd=repository,
        env={**os.environ, "PYTHONPATH": str(repository)},
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
