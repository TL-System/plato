"""Retired integrations must stay unavailable through their old imports."""

import importlib.util

import pytest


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
    ],
)
def test_retired_runtime_modules_are_unavailable(module_name):
    assert importlib.util.find_spec(module_name) is None
