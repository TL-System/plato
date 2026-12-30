"""Exercise registry lookup and worker imports without pytest's imported plugins."""

import multiprocessing as mp
import os
import struct
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

from plato.callbacks.trainer import TrainerCallback

EXCLUDED = {
    "transformers",
    "peft",
    "datasets",
    "timm",
    "lightly",
    "opacus",
    "scipy",
    "boto3",
    "tenseal",
    "lighteval",
}


def _plain():
    assert not (loaded := EXCLUDED.intersection(sys.modules)), sorted(loaded)


class _CheckImports(TrainerCallback):
    def on_train_run_end(self, trainer, config, **kwargs):
        assert mp.parent_process() is not None
        _plain()
        Path("training-checked").touch()


def _client():
    from torch import nn

    from plato.clients import registry as clients
    from plato.config import Config
    from plato.models import registry as models

    config = Config()
    _plain()
    assert "dcgan" in list(models.registered_models)
    assert "plato.models.dcgan" not in sys.modules
    models.registered_models["dcgan"] = nn.Identity
    assert isinstance(models.get(model_type="dcgan"), nn.Identity)
    assert "plato.models.dcgan" not in sys.modules
    lenet = models.registered_models["lenet5"]
    assert type(models.get(model_type="lenet5")) is lenet
    models.registered_models["lenet5"] = nn.Identity
    assert isinstance(models.get(model_type="lenet5"), nn.Identity)
    models.registered_models["lenet5"] = lenet
    config.args.id = 1
    config.trainer.update(epochs=1, max_concurrency=1)
    config.data.update(download=False, partition_size=2)
    client = clients.get(trainer_callbacks=[_CheckImports])
    assert "torchvision" not in sys.modules
    client.lifecycle_strategy.load_data(client)
    client.configure()
    assert "plato.processors.model_compress" in sys.modules
    assert "plato.processors.model_decompress" not in sys.modules
    assert "torchvision" in sys.modules
    _plain()

    client.require_trainer().train(client.datasource.get_train_set(), client.sampler)
    assert Path("training-checked").exists()
    _plain()

    from plato.datasources import registry as data

    config.data.datasource = "LoRA"
    assert data.registered_datasources[config.data.datasource].DataSource
    assert {"datasets", "transformers"} <= sys.modules.keys()
    config.parameters.lora = {"r": 2, "target_modules": ["q_proj"]}
    from transformers import Qwen3Config, Qwen3ForCausalLM

    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=8,
        )
    ).save_pretrained("tiny")
    assert "peft" not in sys.modules
    models.get(model_type="huggingface", model_name="tiny")
    assert "peft" in sys.modules


def _server():
    from plato.config import Config
    from plato.processors import registry as processors
    from plato.servers import registry as servers

    assert "plato.processors.safetensor_encode" not in sys.modules
    assert "model_encrypt" in list(processors.registered_processors)
    config = Config()
    config.server.do_test = False
    config.trainer.pop("target_accuracy")
    server = servers.get()
    server.configure()
    _plain()
    assert "plato.processors.model_decompress" in sys.modules
    assert "plato.processors.model_compress" not in sys.modules
    assert "plato.processors.model_quantize_qsgd" not in sys.modules
    assert "plato.processors.structured_pruning" not in sys.modules
    assert "fedavg_he" in list(servers.registered_servers)
    assert "torchvision" not in sys.modules
    config.server.do_test = True
    config.data.download = False
    servers.get().configure()
    assert "torchvision" in sys.modules
    _plain()

    from plato.trainers import loss_criterion
    from plato.trainers import registry as trainers
    from plato.utils.s3 import S3

    config.server.type = "fedavg_he"
    assert isinstance(servers.registered_servers[config.server.type], type)
    config.server.type = "fedavg"
    assert "tenseal" in sys.modules
    config.server.s3_endpoint_url = "http://127.0.0.1"
    with pytest.raises(ValueError, match="not been properly configured"):
        S3()
    assert "boto3" in sys.modules
    config.trainer.optimizer = "LARS"
    trainers.get()
    assert "timm" in sys.modules
    config.trainer.type = "gan"
    assert isinstance(trainers.registered_trainers[config.trainer.type], type)
    assert "scipy" in sys.modules
    if find_spec("opacus"):
        config.trainer.type = "diff_privacy"
        assert isinstance(trainers.registered_trainers[config.trainer.type], type)
        assert "opacus" in sys.modules
    if find_spec("lightly"):
        loss_criterion.get(loss_criterion="NTXentLoss")
        assert "lightly" in sys.modules
    if find_spec("lighteval"):
        config.evaluation = {"type": "lighteval"}
        servers.get()
        assert "lighteval" in sys.modules


@pytest.mark.parametrize("role", ["server", "client"])
def test_fedavg_imports_only_its_dependencies(tmp_path, role):
    """Read two local MNIST examples without a network or an existing data cache."""
    raw = tmp_path / "data" / "MNIST" / "raw"
    raw.mkdir(parents=True)
    for split in ("train", "t10k"):
        (raw / f"{split}-images-idx3-ubyte").write_bytes(
            struct.pack(">4I", 2051, 2, 28, 28) + bytes(2 * 28 * 28)
        )
        (raw / f"{split}-labels-idx1-ubyte").write_bytes(
            struct.pack(">2I", 2049, 2) + bytes([0, 1])
        )

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"from tests.test_registry_imports import _{role}; _{role}()",
            "-b",
            ".",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(root),
            "config_file": str(root / "configs/MNIST/fedavg_lenet5.toml"),
            "HF_HUB_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_every_registry_entry_resolves():
    from plato.algorithms import registry as algorithms
    from plato.clients import registry as clients
    from plato.datasources import registry as data
    from plato.models import registry as models
    from plato.processors import registry as processors
    from plato.samplers import registry as samplers
    from plato.servers import registry as servers
    from plato.trainers import registry as trainers

    for registry in (
        servers.registered_servers,
        clients.registered_clients,
        algorithms.registered_algorithms,
        samplers.registered_samplers,
        processors.registered_processors,
        trainers.registered_trainers,
        models.registered_models,
        models.registered_mlx_models,
    ):
        for name in registry:
            if name == "mlx_lenet5" and not find_spec("mlx"):
                with pytest.raises(ModuleNotFoundError, match="mlx.*install"):
                    registry[name]
            elif name == "diff_privacy" and not find_spec("opacus"):
                with pytest.raises(ModuleNotFoundError, match="opacus.*install"):
                    registry[name]
            else:
                assert callable(registry[name]), name
    for factory in models.registered_factories.values():
        assert callable(factory.get)
    for sources in (
        data.registered_datasources,
        data.registered_partitioned_datasources,
    ):
        for source in sources.values():
            assert callable(source.DataSource)


def test_wrong_name_lists_registered_entries(temp_config):
    from plato.processors import registry as processors
    from plato.servers import registry

    temp_config.server.type = "typo"
    with pytest.raises(ValueError, match="typo.*fedavg.*split_learning"):
        registry.get()

    temp_config.clients.outbound_processors = ["typo"]
    with pytest.raises(ValueError, match="typo.*model_compress"):
        processors.get("Server")


def test_server_checks_the_clients_encryption_dependency(temp_config, monkeypatch):
    from plato.processors import registry

    temp_config.server.type = "fedavg_he"
    temp_config.clients.outbound_processors = ["model_encrypt"]
    temp_config.clients.inbound_processors = ["model_decrypt"]
    monkeypatch.setitem(sys.modules, "tenseal", None)
    with pytest.raises(ModuleNotFoundError, match="tenseal.*install"):
        registry.get("Server")


@pytest.mark.parametrize(
    ("setting", "value"), [("optimizer", "LARS"), ("lr_scheduler", "timm")]
)
def test_missing_timm_stops_at_setup(temp_config, monkeypatch, setting, value):
    from plato.trainers import registry

    temp_config.trainer.model_name = "lenet5"
    temp_config.trainer[setting] = value
    monkeypatch.setitem(sys.modules, "timm", None)
    with pytest.raises(ModuleNotFoundError, match="timm.*install"):
        registry.get()


@pytest.mark.parametrize("package", ["lightly", "lighteval"])
def test_missing_extra_stops_before_training(temp_config, monkeypatch, package):
    from plato.servers import registry

    temp_config.trainer.model_name = "lenet5"
    temp_config.server.do_test = False
    if package == "lightly":
        temp_config.trainer.type = "self_supervised_learning"
    else:
        temp_config.evaluation = {"type": "lighteval"}
        monkeypatch.delitem(sys.modules, "lighteval.pipeline", raising=False)
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ModuleNotFoundError, match=rf"{package}.*install"):
        registry.get().configure()


@pytest.mark.parametrize(
    ("provider", "package"),
    [("HuggingFace", "datasets"), ("LoRA", "transformers"), ("MNIST", "torchvision")],
)
def test_missing_client_data_package_stops_before_round_one(
    temp_config, monkeypatch, provider, package
):
    from plato.servers import registry

    temp_config.server.do_test = False
    temp_config.trainer.model_name = "lenet5"
    temp_config.data.datasource = provider
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ModuleNotFoundError, match=rf"{package}.*install"):
        registry.get().configure()


def test_only_resnet_encoder_needs_torchvision(temp_config, monkeypatch):
    from plato.models import registry

    monkeypatch.setitem(sys.modules, "torchvision", None)
    assert registry.get(model_type="cnn_encoder", model_name="lenet5")
    with pytest.raises(ModuleNotFoundError, match="torchvision.*install"):
        registry.get(model_type="cnn_encoder", model_name="resnet18")


def test_mlx_setup_names_the_extra(temp_config, monkeypatch):
    from plato.trainers import mlx, registry

    temp_config.trainer.type = "mlx"
    monkeypatch.setattr(mlx, "mx", None)
    with pytest.raises(mlx.MLXNotAvailableError, match="uv sync --extra mlx"):
        registry.get()


def test_missing_peft_stops_before_loading_base_weights(temp_config, monkeypatch):
    from plato.models import huggingface, registry

    temp_config.parameters.lora = {"r": 2}
    monkeypatch.setitem(sys.modules, "peft", None)
    monkeypatch.setattr(
        huggingface.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: pytest.fail("Base model loading started"),
    )
    with pytest.raises(ModuleNotFoundError, match="peft.*install"):
        registry.get(model_type="huggingface", model_name="local")


def test_replacement_does_not_require_the_builtin_package(temp_config, monkeypatch):
    from types import SimpleNamespace

    from plato.datasources import registry as sources
    from plato.servers import registry

    class LocalData:
        def get_test_set(self):
            return [1, 2]

    temp_config.data.datasource = "HuggingFace"
    temp_config.trainer.model_name = "lenet5"
    monkeypatch.setitem(
        sources.registered_datasources,
        "HuggingFace",
        SimpleNamespace(DataSource=LocalData),
    )
    monkeypatch.setitem(sys.modules, "datasets", None)
    server = registry.get()
    server.configure()
    assert server.testset == [1, 2]
