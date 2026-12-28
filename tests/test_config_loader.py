"""Tests for the TOML configuration loader and ConfigNode helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from plato.config import Config, ConfigNode, TomlConfigLoader
from plato.utils import toml_writer


def test_toml_loader_resolves_include_and_overrides(tmp_path: Path):
    base_path = tmp_path / "clients_base.toml"
    base_path.write_text('type = "simple"\n', encoding="utf-8")

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
[clients]
include = "clients_base.toml"
per_round = 2
""",
        encoding="utf-8",
    )

    loader = TomlConfigLoader(config_path)
    config = loader.load()

    assert config["clients"]["type"] == "simple"
    assert config["clients"]["per_round"] == 2


def test_toml_loader_handles_none_and_mixed_lists(tmp_path: Path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
[runner]
load_from = { null = true }

[[runner.workflow]]
value = "train"

[[runner.workflow]]
value = 1
""",
        encoding="utf-8",
    )

    loader = TomlConfigLoader(config_path)
    config = loader.load()

    assert config["runner"]["load_from"] is None
    assert config["runner"]["workflow"] == ["train", 1]


def test_config_node_replace_and_asdict():
    node = Config.node_from_dict({"clients": {"type": "simple", "per_round": 1}})
    assert isinstance(node, ConfigNode)
    assert node.clients.type == "simple"

    updated = node.clients._replace(per_round=5)
    assert updated.per_round == 5
    assert node.clients.per_round == 1
    assert updated._asdict() == {"per_round": 5, "type": "simple"}


def test_cli_arguments_override_config_values(tmp_path: Path, monkeypatch):
    config_base = tmp_path / "config_base"
    cli_base = tmp_path / "cli_base"
    config_path = tmp_path / "override_config.toml"

    config_data = {
        "clients": {"type": "simple", "total_clients": 1, "per_round": 1},
        "server": {"address": "127.0.0.1", "port": 8000},
        "data": {"datasource": "toy"},
        "trainer": {"type": "basic", "rounds": 1},
        "algorithm": {"type": "fedavg"},
        "general": {"base_path": str(config_base)},
    }

    toml_writer.dump(config_data, config_path)

    monkeypatch.delenv("config_file", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            sys.argv[0],
            "--config",
            str(config_path),
            "--port",
            "9100",
            "--base",
            str(cli_base),
        ],
    )

    Config._instance = None
    if hasattr(Config, "args"):
        delattr(Config, "args")
    Config._cli_overrides = {}

    config = Config()

    assert config.server.port == 9100
    assert Config.server.port == 9100
    assert Config._cli_overrides["port"] is True
    assert Config.args.port is None
    assert Config.params["base_path"] == str(cli_base)
    assert cli_base.is_dir()

    Config._instance = None
    if hasattr(Config, "args"):
        delattr(Config, "args")
    Config._cli_overrides = {}


def test_config_base_path_used_without_cli_override(tmp_path: Path, monkeypatch):
    config_base = tmp_path / "config_base"
    config_path = tmp_path / "config.toml"

    config_data = {
        "clients": {"type": "simple", "total_clients": 1, "per_round": 1},
        "server": {"address": "127.0.0.1", "port": 8000},
        "data": {"datasource": "toy"},
        "trainer": {"type": "basic", "rounds": 1},
        "algorithm": {"type": "fedavg"},
        "general": {"base_path": str(config_base)},
    }

    toml_writer.dump(config_data, config_path)

    monkeypatch.delenv("config_file", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            sys.argv[0],
            "--config",
            str(config_path),
        ],
    )

    Config._instance = None
    if hasattr(Config, "args"):
        delattr(Config, "args")
    Config._cli_overrides = {}

    config = Config()

    assert config.server.port == 8000
    assert Config.args.port is None
    assert Config.params["base_path"] == str(config_base)
    assert config_base.is_dir()

    Config._instance = None
    if hasattr(Config, "args"):
        delattr(Config, "args")
    Config._cli_overrides = {}


def test_config_loads_evaluation_section(tmp_path: Path, monkeypatch):
    """Test that [evaluation] configuration is properly loaded."""
    config_base = tmp_path / "runtime"
    config_path = tmp_path / "config.toml"

    config_data = {
        "clients": {"type": "simple", "total_clients": 2, "per_round": 1},
        "server": {"address": "127.0.0.1", "port": 8000},
        "data": {"datasource": "MNIST"},
        "trainer": {"type": "basic", "rounds": 1, "epochs": 1, "batch_size": 10},
        "algorithm": {"type": "fedavg"},
        "evaluation": {
            "type": "lighteval",
            "max_samples": 128,
            "tasks": "leaderboard|arc:easy|0|0",
        },
    }

    toml_writer.dump(config_data, config_path)

    monkeypatch.delenv("config_file", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            sys.argv[0],
            "--config",
            str(config_path),
            "--base",
            str(config_base),
        ],
    )

    Config._instance = None
    if hasattr(Config, "args"):
        delattr(Config, "args")
    Config._cli_overrides = {}

    config = Config()

    assert hasattr(config, "evaluation")
    assert config.evaluation.type == "lighteval"
    assert config.evaluation.max_samples == 128
    assert config.evaluation.tasks == "leaderboard|arc:easy|0|0"

    Config._instance = None
    if hasattr(Config, "args"):
        delattr(Config, "args")
    Config._cli_overrides = {}

def test_is_central_server_requires_cross_silo_true(tmp_path: Path, monkeypatch):
    """Central-server detection should respect `cross_silo = false`."""
    config_path = tmp_path / "config.toml"
    config_data = {
        "clients": {"type": "simple", "total_clients": 1, "per_round": 1},
        "server": {"address": "127.0.0.1", "port": 8000},
        "data": {"datasource": "toy"},
        "trainer": {"type": "basic", "rounds": 1},
        "algorithm": {"type": "fedavg", "cross_silo": False},
    }

    toml_writer.dump(config_data, config_path)

    monkeypatch.delenv("config_file", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            sys.argv[0],
            "--config",
            str(config_path),
        ],
    )

    Config._instance = None
    if hasattr(Config, "args"):
        delattr(Config, "args")
    Config._cli_overrides = {}

    config = Config()

    assert Config.is_central_server() is False
    assert getattr(config.algorithm, "cross_silo", False) is False

    Config._instance = None
    if hasattr(Config, "args"):
        delattr(Config, "args")
    Config._cli_overrides = {}


def test_toml_loader_allows_shared_includes(tmp_path: Path):
    """Shared include files should not be treated as circular includes."""
    common = tmp_path / "common.toml"
    first = tmp_path / "first.toml"
    second = tmp_path / "second.toml"
    config_path = tmp_path / "config.toml"

    common.write_text("seed = 7\n", encoding="utf-8")
    first.write_text(
        """
include = "common.toml"
alpha = 1
""",
        encoding="utf-8",
    )
    second.write_text(
        """
include = "common.toml"
beta = 2
""",
        encoding="utf-8",
    )
    config_path.write_text(
        """
[runner]
include = ["first.toml", "second.toml"]
""",
        encoding="utf-8",
    )

    loader = TomlConfigLoader(config_path)
    config = loader.load()

    assert config["runner"]["seed"] == 7
    assert config["runner"]["alpha"] == 1
    assert config["runner"]["beta"] == 2


def test_toml_loader_detects_circular_includes(tmp_path: Path):
    """Mutually recursive includes should still raise a clear error."""
    first = tmp_path / "first.toml"
    second = tmp_path / "second.toml"

    first.write_text('include = "second.toml"\n', encoding="utf-8")
    second.write_text('include = "first.toml"\n', encoding="utf-8")

    loader = TomlConfigLoader(first)
    with pytest.raises(ValueError, match="Circular include detected"):
        _ = loader.load()


def test_config_reload_discards_optional_sections_in_both_orders(tmp_path, monkeypatch):
    """Exercise successive production loads within one fixture lifetime (F13)."""
    required = {
        "clients": {"total_clients": 2, "per_round": 1},
        "server": {"address": "127.0.0.1", "port": 8000},
        "data": {"datasource": "MNIST"},
        "trainer": {"rounds": 1},
        "algorithm": {"type": "fedavg"},
    }
    optional = {
        "general": {"base_path": str(tmp_path / "from_config")},
        "evaluation": {"type": "lighteval"},
        "results": {"types": "round, loss", "result_path": "custom_results"},
        "parameters": {"optimizer": {"lr": 0.02}},
    }
    paths = [tmp_path / "minimal.toml", tmp_path / "optional.toml"]
    toml_writer.dump(required, paths[0])
    toml_writer.dump({**required, **optional}, paths[1])
    monkeypatch.delenv("config_file", raising=False)

    for reset_mode in ("legacy", "public"):
        for has_optional in (False, True, False, True, True, False):
            monkeypatch.setattr(
                sys, "argv", ["plato", "-c", str(paths[int(has_optional)]),
                              "--base", str(tmp_path / "cli")]
            )
            # No fixture runs between these transitions. Cover both the public
            # reset and historical callers which invalidate _instance directly.
            if reset_mode == "legacy":
                Config._instance = None
            else:
                Config.reset()
                assert all(not hasattr(Config, key) for key in optional)
                assert Config._cli_overrides == {}
                assert Config.client_sleep_times is None
            config = Config()
            assert all(hasattr(config, key) == has_optional for key in optional)
            assert Config.params["base_path"] == str(tmp_path / "cli")
            expected = (
                "round, loss" if has_optional else "round, accuracy, elapsed_time"
            )
            assert Config.params["result_types"] == expected
            assert Config.args.port is None


def test_speed_simulation_preserves_rng_and_seeded_values(temp_config):
    import numpy as np

    Config.clients.random_seed = 7
    Config.clients.max_sleep_time = 60
    Config.clients.simulation_distribution = Config.node_from_dict(
        {"distribution": "uniform", "low": 2.0, "high": 3.0}
    )
    before = np.random.get_state()
    actual = Config.simulate_client_speed()
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    # Independent fixed reference for NumPy's historical seed-7 draws.
    np.testing.assert_allclose(actual, [2.076308289373957, 2.7799187922401147])
    np.testing.assert_array_equal(Config.simulate_client_speed(), actual)


def test_real_nested_list_null_and_include_errors(tmp_path):
    (tmp_path / "base.toml").write_text(
        "[trainer]\nitems = [1]\nnone = {null = true}\n"
    )
    (tmp_path / "middle.toml").write_text(
        'include = "base.toml"\n[trainer]\nitems = [2]\n'
    )
    (tmp_path / "leaf.toml").write_text('include = ["middle.toml", "base.toml"]\n')
    assert TomlConfigLoader(tmp_path / "leaf.toml").load()["trainer"] == {
        "items": [1, 2, 1],
        "none": None,
    }
    (tmp_path / "leaf.toml").write_text('include = "missing.toml"\n')
    with pytest.raises(FileNotFoundError):
        TomlConfigLoader(tmp_path / "leaf.toml").load()
    (tmp_path / "base.toml").write_text('include = "leaf.toml"\n')
    (tmp_path / "leaf.toml").write_text('include = "base.toml"\n')
    with pytest.raises(ValueError, match="Circular include"):
        TomlConfigLoader(tmp_path / "leaf.toml").load()


def test_nested_include_order_deep_overrides_and_list_concatenation(tmp_path):
    included = tmp_path / "included"
    included.mkdir()
    (included / "base.toml").write_text(
        'items = [1]\n[nested]\nkeep = 3\nreplace = 4\n'
    )
    (included / "second.toml").write_text(
        'include = "base.toml"\nitems = [2]\n[nested]\nreplace = 5\n'
    )
    root = tmp_path / "config.toml"
    root.write_text(
        'include = "included/second.toml"\nitems = [3]\n[nested]\nreplace = 6\n'
    )
    assert TomlConfigLoader(root).load() == {
        "items": [1, 2, 3], "nested": {"keep": 3, "replace": 6}
    }


@pytest.mark.parametrize("directive", ['include = 3', 'include = "missing.toml"'])
def test_invalid_include_fails_usefully(tmp_path, directive):
    root = tmp_path / "config.toml"
    root.write_text(directive)
    if directive.endswith("3"):
        with pytest.raises(TypeError, match="string or list"):
            TomlConfigLoader(root).load()
    else:
        with pytest.raises(FileNotFoundError, match="missing.toml"):
            TomlConfigLoader(root).load()


def test_environment_config_and_client_cli_overrides(temp_config, monkeypatch):
    # config_file is the established worker-process config channel, even when
    # --config also appears. Client --id keeps the edge-server --port visible.
    monkeypatch.setenv("config_file", str(Config.config_path))
    monkeypatch.setattr(sys, "argv", ["plato", "-c", "missing.toml", "-i", "2",
                                     "-p", "9001", "--server", "127.0.0.2:9002",
                                     "--base", Config.params["base_path"]])
    Config.reset()
    config = Config()
    assert Config.args.id == 2
    assert Config.args.port == 9001
    assert config.server.port == 9002
    assert config.server.address == "127.0.0.2"


@pytest.mark.parametrize(
    ("filename", "anchor"),
    [
        ("fedunlearning_adahessian_MNIST_lenet5.toml", "adahessian"),
        ("fedavg_resnet18_torchhub.toml", "torch-hub"),
        ("fedavg_shakespeare_bert.toml", "bert-shakespeare"),
        ("split_learning_wikitext2_llama2.toml", "older-split-llm-recipes"),
        ("split_learning_wikitext2_opt350m.toml", "older-split-llm-recipes"),
        ("fedavg_wideresnet.toml", "cifar10-wideresnet"),
        ("test_enhance_resnet18.toml", "cifar10-test-enhance"),
        ("fedavg_alexnet.toml", "tinyimagenet-alexnet"),
        ("fedavg_googlenet.toml", "tinyimagenet-googlenet"),
        ("fedavg_inceptionv3.toml", "tinyimagenet-inceptionv3"),
        ("fedavg_squeezenet.toml", "tinyimagenet-squeezenet"),
        ("fedavg_general_mlp.toml", "purchase100-general"),
        ("fedavg_customized_multilayer.toml", "purchase100-custom"),
        ("fedavg_shakespeare_distilgpt2.toml", "shakespeare-distilgpt2"),
        ("fedavg_wikitext2_gpt2.toml", "wikitext2-gpt2"),
        ("mocov2_CIFAR10_resnet18.toml", "moco"),
        ("simsiam_CIFAR10_resnet18.toml", "simsiam"),
        ("swav_CIFAR10_resnet18.toml", "swav"),
        ("smog_CIFAR10_resnet18.toml", "smog"),
        ("cs_maml_MNIST_lenet5.toml", "cs-maml"),
        ("fl_maml_MNIST_lenet5.toml", "fl-maml"),
        ("fjord_resnet18_dynamic.toml", "fjord"),
        ("norm_bounding_MNIST_lenet5.toml", "norm-bounding"),
        ("split_learning_wikitext2_gpt2.toml", "split-learning-gpt2"),
        ("split_learning_wikitext2_gpt2_attack.toml", "split-learning-gpt2"),
        ("split_learning_wikitext2_gpt2_lora.toml", "split-learning-gpt2"),
        ("subfedavg_MNIST_lenet5.toml", "sub-fedavg"),
        ("subcs_MNIST_lenet5.toml", "subcs"),
        ("attack_adaptive_MNIST_lenet5.toml", "attack-adaptive"),
        ("fedsaw_MNIST_lenet5.toml", "fedsaw"),
        ("fedavg_lenet5_mpc_additive.toml", "mpc"),
        ("fedavg_lenet5_mpc_shamir.toml", "mpc"),
    ],
)
def test_missing_retired_recipe_has_archive_guidance(
    tmp_path, monkeypatch, filename, anchor
):
    target = tmp_path / filename
    monkeypatch.delenv("config_file", raising=False)
    monkeypatch.setattr(sys, "argv", ["plato", "--config", str(target)])
    with pytest.raises(ValueError) as error:
        Config()
    assert str(error.value) == (
        f"The configuration '{target}' was retired. "
        f"See https://platodocs.netlify.app/examples/archived/#{anchor}"
    )


def test_existing_custom_recipe_with_historical_name_still_loads(tmp_path, monkeypatch):
    from tests.integration.utils import build_minimal_config

    config = build_minimal_config()
    config["trainer"]["optimizer"] = "Adam"
    target = tmp_path / "fedunlearning_adahessian_MNIST_lenet5.toml"
    toml_writer.dump(config, target)
    monkeypatch.setenv("config_file", str(target))
    monkeypatch.setattr(sys, "argv", ["plato", "--base", str(tmp_path)])
    assert Config().trainer.optimizer == "Adam"


def test_settings_that_nothing_reads_still_load(tmp_path, monkeypatch):
    from tests.integration.utils import build_minimal_config

    config = build_minimal_config()
    config["results"] = {"plot": "round-accuracy", "types": "round, accuracy"}
    config["data"].update(test_partition_size=100, concurrent_download=True)
    config["trainer"]["parallelized"] = False
    config["algorithm"]["attack_round"] = 1
    target = tmp_path / "config.toml"
    toml_writer.dump(config, target)
    monkeypatch.setenv("config_file", str(target))
    monkeypatch.setattr(sys, "argv", ["plato", "--base", str(tmp_path)])
    assert Config().params["result_types"] == "round, accuracy"
    assert "plot_pairs" not in Config().params
