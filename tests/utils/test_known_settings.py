"""Misspelled settings are pointed out; other unknown ones stay silent."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from plato.config import ConfigNode, TomlConfigLoader
from plato.utils.known_settings import SETTINGS, warn_about_misspelled_settings

ROOT = Path(__file__).resolve().parents[2]


def warnings(caplog, config):
    caplog.clear()
    warn_about_misspelled_settings(config)
    return caplog.messages


def test_list_has_every_setting_that_plato_reads_directly():
    section = rf"\bConfig(?:\(\))?\.({'|'.join(SETTINGS)})"
    reads = [
        rf"{section}\.(\w+)\b(?!\()",  # Config().server.port, but no method calls
        rf"\b(?:has|get)attr\({section}, '(\w+)'",
        rf"{section}\.get\('(\w+)'",
        rf"{section}\['(\w+)'\]",
    ]
    missing = set()
    for path in (ROOT / "plato").rglob("*.py"):
        # Unparsing puts each expression on one line, with single quotes.
        source = ast.unparse(ast.parse(path.read_text(encoding="utf-8")))
        for name, setting in (m for read in reads for m in re.findall(read, source)):
            if setting not in SETTINGS[name]:
                missing.add(f"{name}.{setting}")
    assert not missing, "Add these to plato/utils/known_settings.py."


def test_shipped_configs_give_no_warning(caplog):
    paths = [*ROOT.glob("configs/**/*.toml"), *ROOT.glob("examples/**/*.toml")]
    configs = [TomlConfigLoader(path).load() for path in paths]
    # The others hold one section, for `include`, or describe a package.
    configs = [config for config in configs if "clients" in config]
    assert len(configs) > 50
    for config in configs:
        assert warnings(caplog, config) == []


@pytest.mark.parametrize(
    "written, meant",
    [
        ("server.random_sede", "server.random_seed"),
        ("trainer.epoch", "trainer.epochs"),
        ("trainer.epohcs", "trainer.epochs"),
        ("trainer.batchsize", "trainer.batch_size"),
        ("trainer.max_concurency", "trainer.max_concurrency"),
        ("clients.per-round", "clients.per_round"),
        ("data.ssampler", "data.sampler"),
        ("parameters.optimiser", "parameters.optimizer"),
        ("sever", "server"),
    ],
)
def test_misspelled_name_is_pointed_out(caplog, written, meant):
    *section, name = written.split(".")
    config = {section[0]: {name: 1}} if section else {name: {}}
    assert warnings(caplog, ConfigNode.from_object(config)) == [
        f'Unknown setting "{written}". Did you mean "{meant}"?'
    ]


def test_own_settings_and_free_tables_stay_silent(caplog):
    config = {
        "clients": {"my_attack": "none", "warmup": 3},
        "my_section": {"port": 1},
        "parameters": {"optimizer": {"momentun": 0.9}},
    }
    assert warnings(caplog, config) == []


def test_custom_metric_may_have_a_name_close_to_accuracy(caplog):
    assert warnings(caplog, {"trainer": {"target_top_accuracy": 0.9}}) == []


@pytest.mark.parametrize("client, count", [([], 1), (["--id", "1"], 0)])
def test_only_the_server_process_warns(tmp_path, client, count):
    config, script = tmp_path / "config.toml", tmp_path / "run.py"
    config.write_text(
        "[clients]\n[server]\nrandom_sede = 1\n[data]\n[trainer]\n[algorithm]\n"
    )
    # A spawned process imports the script again and so loads the config again.
    script.write_text(
        "import multiprocessing\n"
        "from plato.config import Config\n"
        "Config()\n"
        "if __name__ == '__main__':\n"
        "    worker = multiprocessing.get_context('spawn').Process(target=Config)\n"
        "    worker.start()\n"
        "    worker.join()\n"
        "    assert worker.exitcode == 0\n"
    )
    result = subprocess.run(
        [sys.executable, script, "-c", config, "-b", tmp_path, *client],
        capture_output=True,
        text=True,
        check=True,
        env={
            **{key: os.environ[key] for key in os.environ if key != "config_file"},
            "PYTHONPATH": str(ROOT),
        },
    )
    assert result.stderr.count("Did you mean") == count
