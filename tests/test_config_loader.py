"""Tests for the TOML configuration loader and ConfigNode helpers."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from plato.config import Config, ConfigNode, TomlConfigLoader
from plato.utils import toml_writer
from tests.integration.utils import build_minimal_config


def test_load_replaces_only_the_active_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ipykernel", "-f", "kernel.json"])
    monkeypatch.setenv("config_file", str(tmp_path / "missing.toml"))
    logger = logging.getLogger()
    before = logger.level, logger.handlers[:]
    path = tmp_path / "run.toml"
    data = build_minimal_config(trainer_type="diff_privacy")
    data["trainer"].update(dp_epsilon=3, dp_delta=1e-6, dp_max_grad_norm=0.7)
    data["clients"]["speed_simulation"] = True
    data["results"] = {"types": "round, accuracy"}
    toml_writer.dump(data, path)
    first = Config.load(path, base=tmp_path)
    first.params["session_id"] = "first"
    first.trainer = first.trainer._replace(epochs=7)
    assert Config() is first and Config().trainer.epochs == 7
    assert not hasattr(Config, "trainer") and not hasattr(first, "config")
    assert first.params["base_path"] == str(tmp_path)

    toml_writer.dump(build_minimal_config(), path)
    second = Config.load(path, base=tmp_path)
    assert Config() is second and second is not first
    assert not hasattr(second, "results")
    assert second.client_sleep_times is None
    assert "session_id" not in second.params
    assert first.params["session_id"] == "first"
    assert first.client_sleep_times is not None
    assert first.trainer == {**data["trainer"], "epochs": 7}
    assert second.trainer.epochs == 1
    assert (logger.level, logger.handlers) == before


def test_failed_replacement_keeps_settings_and_runtime_state(tmp_path):
    path = tmp_path / "run.toml"
    data = build_minimal_config(trainer_type="diff_privacy")
    data["trainer"].update(dp_epsilon=5, dp_delta=1e-5, dp_max_grad_norm=0.8)
    toml_writer.dump(data, path)
    active = Config.load(path, base=tmp_path)
    active.params["session_id"] = "original"
    params = active.params.copy()
    with pytest.raises(FileNotFoundError):
        Config.load(tmp_path / "missing.toml")
    path.write_text("[clients]\n[server]\n[data]\n[algorithm]\n")
    with pytest.raises(AttributeError, match="trainer"):
        Config.load(path, base=tmp_path)
    toml_writer.dump(build_minimal_config(), path)
    with pytest.raises(OSError):
        Config.load(path, base=path)
    assert Config() is active
    assert active.trainer == data["trainer"]
    assert active.params == params


@pytest.mark.parametrize(
    "setting, value",
    [
        *[(name, '"false"') for name in """
            clients.do_test clients.speed_simulation clients.sleep_simulation
            clients.comm_simulation clients.compute_comm_time clients.enable_reconnect
            clients.random_mask clients.exact_retrain clients.adaptive
            server.do_test server.edge_do_test server.synchronous server.use_https
            server.disable_clients server.simulate_wall_time server.request_update
            server.adaptive_mixing server.mia_eval server.do_clustered_test
            server.do_optimized_clustering server.robustness
            data.download data.reload_data data.load_train data.load_test
            data.pack_sequences data.celeba_targets.attr data.celeba_targets.identity
            trainer.preserve_optimizer_state trainer.gradient_checkpointing
            trainer.global_lr_scheduler trainer.create_graph trainer.retain_graph
            algorithm.cross_silo algorithm.adaptive_alpha algorithm.blend_clients
            algorithm.blend_modalities algorithm.adaptive_divergence_scale
            algorithm.use_cosine_annealing algorithm.shuffle_batches
            algorithm.train_local_first algorithm.boxed algorithm.clip
            algorithm.dummy_eval algorithm.fishing algorithm.init_params
            algorithm.lr_decay algorithm.match_weights algorithm.reset_param_weights
            algorithm.share_gradients algorithm.target_eval algorithm.use_updates
            results.record_clients_accuracy general.debug evaluation.fail_on_error
            evaluation.show_progress evaluation.model_parallel
        """.split()],
        ("clients.test_interval", "0"),
        ("clients.test_interval", "true"),
        ("clients.test_interval", "1.5"),
        ("algorithm.log_interval", "-1"),
        ("server.periodic_interval", "0"),
        ("server.ping_interval", "0"),
        ("server.ping_timeout", "-1"),
        ("server.payload_timeout", "inf"),
        ("server.device_wait_timeout", "nan"),
        ("server.desired_duration", "-1"),
        ("clients.avg_training_time", "inf"),
        ("clients.max_sleep_time", "-1.5"),
        ("clients.shutdown_delay", "-inf"),
        ("clients.simulation_distribution.mean", "nan"),
        ("clients.simulation_distribution.sd", "-1"),
        ("clients.simulation_distribution.low", "-1"),
        ("clients.simulation_distribution.high", "inf"),
        ("clients.simulation_distribution.distribution", '"paroto"'),
        ("clients.simulation_distribution", '"pareto"'),
        ("data.partition_distribution", '"uniform"'),
        ("data.partition_distribution.distribution", '"unform"'),
        ("data.label_distribution", '"niid"'),
        ("clients.sleep_simulation", "true"),
    ],
)
def test_invalid_value_stops_cli_load(tmp_path, monkeypatch, setting, value):
    path = tmp_path / "run.toml"
    toml_writer.dump(build_minimal_config(), tmp_path / "base.toml")
    path.write_text(f'include = "base.toml"\n{setting} = {value}\n')
    monkeypatch.delenv("config_file", raising=False)
    monkeypatch.setattr(sys, "argv", ["plato", "-c", str(path), "-b", str(tmp_path)])
    with pytest.raises(ValueError) as error:
        Config()
    assert setting in str(error.value)


def test_check_values_after_overrides(tmp_path):
    data = build_minimal_config()
    data["clients"].update(do_test="false", test_interval=0)
    toml_writer.dump(data, tmp_path / "base.toml")
    path = tmp_path / "run.toml"
    path.write_text(
        'include = "base.toml"\n[clients]\ndo_test = false\ntest_interval = 1\n'
        'max_sleep_time = 0\navg_training_time = 0\nshutdown_delay = 0\n'
        '[server]\nperiodic_interval = 0.25\n'
    )
    config = Config.load(path, base=tmp_path)
    assert config.clients.do_test is False
    assert config.server.periodic_interval == 0.25
    path.write_text('include = "base.toml"\n')
    with pytest.raises(ValueError, match=r"clients\.do_test.*true or false"):
        Config.load(path, base=tmp_path)
    assert Config() is config


def test_trainer_lr_names_the_only_optimizer_setting(tmp_path):
    path = tmp_path / "run.toml"
    data = build_minimal_config()
    data["trainer"]["lr"] = 0.5
    toml_writer.dump(data, path)
    with pytest.raises(ValueError, match=r"trainer\.lr.*\[parameters\.optimizer\].*lr"):
        Config.load(path, base=tmp_path)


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

    data = build_minimal_config()
    data["general"] = {"base_path": str(config_base)}
    toml_writer.dump(data, config_path)
    monkeypatch.delenv("config_file", raising=False)
    monkeypatch.setattr(
        sys, "argv",
        ["plato", "-c", str(config_path), "--port", "9100", "--base", str(cli_base)],
    )
    config = Config()
    assert config.server.port == 9100
    assert config.args.port is None
    assert config.params["base_path"] == str(cli_base)
    assert cli_base.is_dir() and not config_base.exists()


def test_config_base_path_used_without_cli_override(tmp_path: Path, monkeypatch):
    config_base = tmp_path / "config_base"
    config_path = tmp_path / "config.toml"
    data = build_minimal_config()
    data["general"] = {"base_path": str(config_base)}
    toml_writer.dump(data, config_path)
    monkeypatch.delenv("config_file", raising=False)
    monkeypatch.setattr(sys, "argv", ["plato", "--config", str(config_path)])
    config = Config()
    assert config.server.port == 8000
    assert config.args.port is None
    assert config.params["base_path"] == str(config_base)
    assert config_base.is_dir()
    assert Config.load(config_path).params["base_path"] == str(config_base)


def test_config_loads_evaluation_section(tmp_path: Path):
    path = tmp_path / "config.toml"
    data = build_minimal_config()
    data["evaluation"] = {
        "type": "lighteval",
        "max_samples": 128,
        "tasks": "leaderboard|arc:easy|0|0",
    }
    toml_writer.dump(data, path)
    config = Config.load(path, base=tmp_path)
    assert config.evaluation.type == "lighteval"
    assert config.evaluation.max_samples == 128
    assert config.evaluation.tasks == "leaderboard|arc:easy|0|0"


def test_is_central_server_requires_cross_silo_true(tmp_path: Path):
    path = tmp_path / "config.toml"
    data = build_minimal_config()
    data["algorithm"]["cross_silo"] = False
    toml_writer.dump(data, path)
    config = Config.load(path, base=tmp_path)
    assert config.is_central_server() is False
    assert config.algorithm.cross_silo is False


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


def test_failed_load_can_be_retried_without_a_reset(tmp_path, monkeypatch):
    path = tmp_path / "run.toml"
    monkeypatch.setenv("config_file", str(path))
    monkeypatch.setattr(sys, "argv", ["plato", "--base", str(tmp_path)])
    incomplete = build_minimal_config(total_clients=7)
    del incomplete["trainer"]
    toml_writer.dump(incomplete, path)
    with pytest.raises(AttributeError, match="trainer"):
        Config()

    toml_writer.dump(build_minimal_config(total_clients=3, rounds=2), path)
    config = Config()
    assert config.clients.total_clients == 3
    assert config.trainer.rounds == 2
    assert config is Config()


def test_config_reload_discards_optional_sections_in_both_orders(tmp_path):
    """Exercise successive production loads within one fixture lifetime (F13)."""
    required = {
        "clients": {"total_clients": 2, "per_round": 1},
        "server": {"address": "127.0.0.1", "port": 8000},
        "data": {"datasource": "MNIST"},
        "trainer": {"rounds": 1},
        "algorithm": {"type": "fedavg"},
    }
    optional = {
        "my_method": {"clip": 0.02},
        "general": {"base_path": str(tmp_path / "from_config")},
        "evaluation": {"type": "lighteval"},
        "results": {"types": "round, loss", "result_path": "custom_results"},
        "parameters": {"optimizer": {"lr": 0.02}},
    }
    paths = [tmp_path / "minimal.toml", tmp_path / "optional.toml"]
    toml_writer.dump(required, paths[0])
    toml_writer.dump({**required, **optional}, paths[1])
    for has_optional in (False, True, False, True, True, False):
        config = Config.load(paths[int(has_optional)], base=tmp_path / "cli")
        assert all(hasattr(config, key) == has_optional for key in optional)
        assert config.client_sleep_times is None
        assert config.params["base_path"] == str(tmp_path / "cli")
        expected = "round, loss" if has_optional else "round, accuracy, elapsed_time"
        assert config.params["result_types"] == expected
        assert config.args.port is None


def test_speed_simulation_rejects_unknown_distribution(temp_config):
    temp_config.clients.simulation_distribution = ConfigNode(distribution="paroto")
    with pytest.raises(ValueError, match="paroto.*pareto.*normal.*zipf.*uniform"):
        temp_config.simulate_client_speed()


def test_speed_simulation_defaults_to_pareto(temp_config):
    delays = temp_config.simulate_client_speed()
    temp_config.clients.simulation_distribution = ConfigNode(distribution="Pareto")
    assert (temp_config.simulate_client_speed() == delays).all()


def test_normal_delays_stay_between_zero_and_the_sleep_limit(temp_config):
    temp_config.clients.update(total_clients=4, random_seed=1, max_sleep_time=1)
    temp_config.clients.simulation_distribution = ConfigNode(distribution="normal")
    assert temp_config.simulate_client_speed().tolist() == [1.0, 0.0, 0.0, 0.0]


def test_negative_base_training_time_fails_at_startup():
    from tests.integration.utils import configure_environment

    config = build_minimal_config()
    config["clients"].update(sleep_simulation=True, avg_training_time=-1)
    with pytest.raises(ValueError, match=r"clients\.avg_training_time"):
        with configure_environment(config):
            pytest.fail("A negative base time must be rejected while loading.")


def test_speed_simulation_preserves_rng_and_seeded_values(temp_config):
    import numpy as np

    temp_config.clients.random_seed = 7
    temp_config.clients.max_sleep_time = 60
    temp_config.clients.simulation_distribution = Config.node_from_dict(
        {"distribution": "uniform", "low": 2.0, "high": 3.0}
    )
    before = np.random.get_state()
    actual = temp_config.simulate_client_speed()
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    # Independent fixed reference for NumPy's seed-7 draws.
    np.testing.assert_allclose(actual, [2.076308289373957, 2.7799187922401147])
    np.testing.assert_array_equal(temp_config.simulate_client_speed(), actual)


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


def test_environment_config_and_client_cli_overrides(tmp_path, monkeypatch):
    path = tmp_path / "run.toml"
    toml_writer.dump(build_minimal_config(), path)
    monkeypatch.setenv("config_file", str(path))
    monkeypatch.setattr(
        sys, "argv",
        ["plato", "-c", "missing.toml", "-i", "2", "-p", "9001",
         "--server", "127.0.0.2:9002", "--base", str(tmp_path),
         "--cpu", "--mps", "--resume", "--log", "info"],
    )
    config = Config()
    assert config.config_path == path
    assert config.args.id == 2
    assert config.args.port == 9001
    assert config.args.cpu and config.args.mps and config.args.resume
    assert config.server.port == 9002
    assert config.server.address == "127.0.0.2"


@pytest.mark.parametrize("from_environment", [False, True])
def test_missing_configuration_file_is_named(tmp_path, monkeypatch, from_environment):
    target = tmp_path / "missing.toml"
    if from_environment:
        monkeypatch.setenv("config_file", str(target))
        monkeypatch.setattr(sys, "argv", ["plato", "-c", "tests/config.toml"])
    else:
        monkeypatch.delenv("config_file", raising=False)
        monkeypatch.setattr(sys, "argv", ["plato", "--config", str(target)])
    with pytest.raises(SystemExit) as error:
        Config()
    assert not hasattr(Config, "args")
    message = str(error.value)
    prefix = f"No such configuration file: {target}."
    assert message.startswith(prefix)
    hint = message.removeprefix(prefix)
    if from_environment:
        assert "config_file" in hint and "-c" not in hint
    else:
        assert "usage:" in hint and "'-c' option" in hint


def test_settings_that_nothing_reads_still_load(tmp_path):
    config = build_minimal_config()
    config["results"] = {"plot": "round-accuracy", "types": "round, accuracy"}
    config["data"].update(test_partition_size=100, concurrent_download=True)
    config["trainer"]["parallelized"] = False
    config["algorithm"]["attack_round"] = 1
    target = tmp_path / "config.toml"
    toml_writer.dump(config, target)
    Config.load(target, base=tmp_path)
    assert Config().params["result_types"] == "round, accuracy"
    assert "plot_pairs" not in Config().params
