"""Retired integrations must stay unavailable through their old imports."""

import importlib
import importlib.util

import pytest

from tests.integration.utils import build_minimal_config, configure_environment


@pytest.mark.parametrize(
    "module_name",
    [
        "plato.models.nanochat",
        "plato.models.smolvla",
        "plato.trainers.nanochat",
        "plato.trainers.lerobot",
        "plato.datasources.nanochat",
        "plato.datasources.lerobot",
        "plato.processors.nanochat_tokenizer",
        "plato.evaluators.nanochat_core",
        "plato.utils.third_party",
        "plato.mpc",
    ],
)
def test_retired_runtime_modules_are_unavailable(module_name):
    assert importlib.util.find_spec(module_name) is None


@pytest.mark.parametrize(
    ("section", "setting", "name", "category"),
    [
        ("clients", "type", "mpc", "client"),
        ("server", "type", "fedavg_mpc_additive", "server"),
        ("server", "type", "fedavg_mpc_shamir", "server"),
        ("clients", "outbound_processors", "mpc_model_encrypt_additive", "processor"),
        ("clients", "outbound_processors", "mpc_model_encrypt_shamir", "processor"),
    ],
)
def test_retired_mpc_names_point_to_the_archive(section, setting, name, category):
    config = build_minimal_config()
    config[section][setting] = [name] if category == "processor" else name
    with configure_environment(config):
        registry = importlib.import_module(f"plato.{category}s.registry")
        arguments = ("Client",) if category == "processor" else ()
        with pytest.raises(ValueError) as error:
            registry.get(*arguments)
    assert str(error.value) == (
        f"The {category} '{name}' was retired. "
        "See https://platodocs.netlify.app/examples/archived/#mpc"
    )
