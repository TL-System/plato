"""Methods that need a finished training refuse to answer before its end."""

import importlib
import sys
from pathlib import Path

import pytest

from plato.callbacks.client import ClientCallback
from plato.clients import simple, split_learning
from plato.clients.strategies import DefaultTrainingStrategy
from plato.config import Config
from plato.trainers import mlx

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

REFUSING = [
    ("model_search/heterofl", "heterofl_client", "HeteroFLLifecycleStrategy"),
    ("model_search/fedrolex", "fedrolex_client", "FedRolexLifecycleStrategy"),
    ("model_search/anycostfl", "anycostfl_client", "AnyCostFLLifecycleStrategy"),
    ("model_search/sysheterofl", "sysheterofl_client", "SysHeteroFLLifecycleStrategy"),
    ("client_selection/oort", "oort_client", "OortReportingStrategy"),
    ("client_selection/pisces", "pisces_client", "PiscesReportingStrategy"),
    ("model_pruning/fedscr", "fedscr_client", "FedSCRReportingStrategy"),
    ("server_aggregation/fednova", "fednova_client", "FedNovaTrainingStrategy"),
    ("customized_client_training/feddyn", "feddyn_client", "FedDynTraining"),
    ("gradient_leakage_attacks", "dlg_client", "DLGTrainingStrategy"),
    ("multimodal/hgb", "hgb_client", "HGBTrainingStrategy"),
    ("customized_client_training/scaffold", "scaffold_callback", "ScaffoldCallback"),
    ("ssl/calibre", "calibre_callback", "CalibreCallback"),
    ("personalized_fl/hermes", "hermes_callback", "HermesCallback"),
]
ANSWERING = [
    ("server_aggregation/moon", "moon_client", "MoonTrainingStrategy"),
    ("server_aggregation/feddf", "feddf_client", "FedDFTrainingStrategy"),
    ("client_selection/afl", "afl_client", "AFLReportingStrategy"),
    ("ssl/fedema", "fedema_callback", "FedEMACallback"),
]


@pytest.fixture
def build(temp_config, monkeypatch):
    """Create a client with one part of an example."""
    loaded = set(sys.modules)

    def create(folder, module, name):
        monkeypatch.syspath_prepend(str(EXAMPLES / folder))
        part = getattr(importlib.import_module(module), name)
        if name.endswith("Callback"):
            return simple.Client(callbacks=[part])
        part = part(loss_decay=0.1) if "Pisces" in name else part()
        for kind in ("lifecycle", "training", "reporting"):
            if name.endswith(f"{kind.title()}Strategy") or name.endswith(kind.title()):
                return simple.Client(**{f"{kind}_strategy": part})
        raise AssertionError(name)

    yield create
    for name in set(sys.modules) - loaded:
        if str(EXAMPLES) in str(getattr(sys.modules[name], "__file__", "")):
            del sys.modules[name]


@pytest.mark.parametrize(("folder", "module", "name"), REFUSING)
def test_method_names_itself_when_it_refuses(build, folder, module, name):
    build(folder, module, name)
    Config().server.request_update = True
    with pytest.raises(ValueError, match=rf"{name}.*server\.request_update"):
        build(folder, module, name)


@pytest.mark.parametrize(("folder", "module", "name"), ANSWERING)
def test_method_that_can_answer_starts(build, folder, module, name):
    Config().server.request_update = True
    build(folder, module, name)


def test_split_learning_refuses(temp_config):
    Config().server.request_update = True
    with pytest.raises(ValueError, match="SplitLearningTrainingStrategy"):
        split_learning.Client()


def test_cross_silo_training_refuses(temp_config):
    Config().server.request_update = True
    Config().algorithm.cross_silo = True
    Config().algorithm.total_silos = 1
    with pytest.raises(ValueError, match="Cross-silo training"):
        simple.Client()


def test_changed_training_must_say_that_it_can_answer(temp_config):
    class Changed(DefaultTrainingStrategy):
        async def train(self, context):
            report, _ = await super().train(context)
            return report, {"something": "else"}

    class Declared(Changed):
        answers_early = True

    Config().server.request_update = True
    with pytest.raises(ValueError, match="Changed"):
        simple.Client(training_strategy=Changed())
    simple.Client(training_strategy=Declared())


def test_callback_added_later_is_checked_too(temp_config):
    class NeedsTheEnd(ClientCallback):
        answers_early = False

    Config().server.request_update = True
    client = simple.Client()
    with pytest.raises(ValueError, match="NeedsTheEnd"):
        client.add_callbacks([NeedsTheEnd])


def test_mlx_trainer_refuses(temp_config):
    """This check needs neither MLX nor its hardware."""
    Config().server.request_update = True
    with pytest.raises(ValueError, match=r"MLX.*server\.request_update"):
        mlx.ComposableMLXTrainer()
