"""Network-free random native Qwen3 coverage; not pretrained qualification."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from tests.integration.utils import configure_environment
from tests.test_utils.qwen3 import (
    REFERENCE_CONFIG,
    create_tiny_qwen3,
    reference_config,
    validate_runtime,
)


@pytest.mark.parametrize(
    "path", [REFERENCE_CONFIG, REFERENCE_CONFIG.with_name("fedavg_opt_lora.toml")]
)
def test_shipped_lora_configs_select_sockets_only_in_clients(path):
    from plato.config import TomlConfigLoader

    with configure_environment(TomlConfigLoader(path).load()) as config:
        from plato.servers.fedavg import Server

        assert "comm_simulation" not in config.server
        assert config.clients.comm_simulation is False
        assert Server().comm_simulation is False


def test_missing_algorithm_type_is_named_in_the_error(tmp_path):
    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    del config["parameters"]["lora"], config["algorithm"]["type"]
    config["server"]["type"] = "fedavg"
    with configure_environment(config, runtime_root=tmp_path):
        from plato.servers import registry

        server = registry.get()
        with pytest.raises(ValueError, match="Algorithm type must be specified"):
            server.configure()


def test_fedavg_lora_requires_adapter_parameters(tmp_path):
    from plato.models.huggingface import Model

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    del config["parameters"]["lora"]
    with configure_environment(config), pytest.raises(
        ValueError, match=r"fedavg_lora.*\[parameters\.lora\]"
    ):
        Model.get()


@pytest.mark.parametrize(
    "file_transfer,injected", [(False, False), (True, False), (False, True)]
)
def test_plain_fedavg_refuses_peft_before_the_first_assignment(
    tmp_path, file_transfer, injected
):
    from plato.algorithms import fedavg
    from plato.servers import registry

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    if not injected:
        config["algorithm"]["type"] = "fedavg"
    config["clients"]["comm_simulation"] = file_transfer
    config["server"]["do_test"] = False
    with configure_environment(config, runtime_root=tmp_path):
        server = registry.get(algorithm=fedavg.Algorithm if injected else None)
        server.configure()
        emit = AsyncMock()
        server.sio = SimpleNamespace(emit=emit)
        with pytest.raises(ValueError, match=r'algorithm\.type = "fedavg_lora"'):
            asyncio.run(server.register_client("worker", 1))
        emit.assert_not_awaited()
        assert not list((tmp_path / "checkpoints").rglob("*.pkl"))


@pytest.mark.parametrize("problem", ["missing", "renamed", "shape"])
def test_adapter_mismatch_rejected_before_loading_any_weights(tmp_path, problem):
    from plato.algorithms.lora import Algorithm
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer

    directory = create_tiny_qwen3(tmp_path / "model")
    with configure_environment(reference_config(directory)):
        algorithm = Algorithm(Trainer(model=Model.get()))
        original = algorithm.extract_weights()
        incoming = {key: value + 1 for key, value in original.items()}
        name, tensor = incoming.popitem()
        if problem == "renamed":
            incoming[f"other.{name}"] = tensor
        elif problem == "shape":
            incoming[name] = tensor[:-1]
        reason = "shape mismatch" if problem == "shape" else "adapter parameter names"
        with pytest.raises(ValueError, match=reason):
            algorithm.load_weights(incoming)
        torch.testing.assert_close(
            algorithm.extract_weights(), original, rtol=0, atol=0
        )


@pytest.mark.parametrize("expanded", [False, True])
def test_adapter_snapshot_matches_peft_without_exporting(
    tmp_path, monkeypatch, expanded
):
    from safetensors.torch import load_file

    from plato.models.huggingface import Model
    from plato.serialization.safetensor import deserialize_tree
    from plato.trainers.huggingface import Trainer

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    if expanded:
        del config["parameters"]["lora"]["task_type"]
    with configure_environment(config):
        model = Model.get()
        if expanded:
            model.resize_token_embeddings(320, mean_resizing=False)
        trainer = Trainer(model=model)
        export = tmp_path / "peft"
        model.save_pretrained(export, save_embedding_layers=expanded)
        expected = load_file(export / "adapter_model.safetensors")
        settings = json.loads((export / "adapter_config.json").read_text())

        def forbidden(*args, **kwargs):
            pytest.fail("A round or worker snapshot must not export a PEFT directory.")

        monkeypatch.setattr(model, "save_pretrained", forbidden)
        trainer.save_model("round.safetensors", str(tmp_path))
        actual = deserialize_tree((tmp_path / "round.safetensors").read_bytes())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        metadata = json.loads((tmp_path / "round.safetensors.hf").read_text())
        assert metadata["adapter_config"] == settings
        assert not model.active_peft_config.inference_mode


def test_final_server_save_loads_directly_with_peft(tmp_path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer
    from plato.utils.checkpoint_paths import checkpoint_name

    directory = create_tiny_qwen3(tmp_path / "model")
    config = reference_config(directory)
    export = tmp_path / "models" / checkpoint_name(str(directory), suffix=".adapter")
    with configure_environment(config, runtime_root=tmp_path):
        model = Model.get()
        trainer = Trainer(model=model)
        history = trainer.run_history
        history.update_metric("round", 1)
        trainer.save_model("round.safetensors")
        history.update_metric("round", 2)
        trainer.set_client_id(1)
        trainer.save_model()
        assert not export.exists()

        trainer.set_client_id(0)
        inputs = torch.tensor([[1, 3, 4]])
        model.eval()
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.add_(0.1)
            expected = model(input_ids=inputs).logits
        trainer.save_model()
        assert export.is_dir()
        base = AutoModelForCausalLM.from_pretrained(directory)
        baseline = base(input_ids=inputs).logits
        assert not torch.allclose(baseline, expected)
        restored = PeftModel.from_pretrained(base, str(export))
        torch.testing.assert_close(restored(input_ids=inputs).logits, expected)
        adapter = restored.peft_config["default"]
        assert adapter.base_model_name_or_path == str(directory)
        assert adapter.revision == config["trainer"]["model_revision"]
        trainer.load_model("round.safetensors")
        assert history.get_metric_values("round") == [1]
        torch.testing.assert_close(model(input_ids=inputs).logits, baseline)
        trainer.load_model()
        assert history.get_metric_values("round") == [1, 2]
        torch.testing.assert_close(model(input_ids=inputs).logits, expected)


@pytest.mark.integration
def test_offline_qwen3_peft_two_client_update_and_checkpoint(tmp_path):
    model_directory = create_tiny_qwen3(tmp_path / "tiny-qwen3")
    config = reference_config(model_directory)
    with configure_environment(config):
        result = validate_runtime(tmp_path / "checkpoints")
    assert result["model_class"] == "Qwen3ForCausalLM"
    assert result["client_sample_counts"] == [2, 3]
    assert result["trainable_parameters"] == 448
    assert result["before_adapter_sha256"] != result["after_adapter_sha256"]
    metadata = json.loads((tmp_path / "checkpoints/global.safetensors.hf").read_text())
    assert metadata["adapter_config"]["revision"] == config["trainer"]["model_revision"]


@pytest.mark.parametrize(
    "lora_override,expected_fragment",
    [
        ({"modules_to_save": ["lm_head"]}, "lm_head.weight"),
        ({"target_modules": ["embed_tokens"]}, "lora_embedding_A"),
        ({"trainable_token_indices": [3, 4]}, "trainable_tokens_delta"),
    ],
)
def test_explicit_peft_state_is_preserved_without_unpinned_embedding_lookup(
    tmp_path,
    monkeypatch,
    lora_override,
    expected_fragment,
):
    from plato.algorithms.lora import Algorithm
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer

    directory = create_tiny_qwen3(tmp_path / "model")
    config = reference_config(directory)
    config["parameters"]["lora"].update(lora_override)
    with configure_environment(config):
        model = Model.get()
        trainer = Trainer(model=model)
        algorithm = Algorithm(trainer)

        def forbidden(*args, **kwargs):
            pytest.fail("Adapter export must not reread unpinned base config.")

        monkeypatch.setattr(type(model.config), "from_pretrained", forbidden)
        payload = algorithm.extract_weights()
        assert any(expected_fragment in key for key in payload)
        trainer.save_model("explicit.safetensors", str(tmp_path))
        saved_logits = trainer.require_model()(
            input_ids=torch.tensor([[1, 3, 4]])
        ).logits
        trainer.load_model("explicit.safetensors", str(tmp_path))
        torch.testing.assert_close(
            trainer.require_model()(input_ids=torch.tensor([[1, 3, 4]])).logits,
            saved_logits,
        )


def test_adapter_checkpoint_rejects_different_pin_and_preserves_active_model(tmp_path):
    from plato.algorithms.lora import Algorithm
    from plato.config import Config
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer
    from tests.test_utils.qwen3 import tensor_digest

    directory = create_tiny_qwen3(tmp_path / "model")
    with configure_environment(reference_config(directory)):
        trainer = Trainer(model=Model.get())
        algorithm = Algorithm(trainer)
        before = tensor_digest(algorithm.extract_weights())
        trainer.save_model("pinned.safetensors", str(tmp_path))
        Config().trainer.model_revision = "different-pin"
        with pytest.raises(ValueError, match="identity mismatch"):
            trainer.load_model("pinned.safetensors", str(tmp_path))
        assert tensor_digest(algorithm.extract_weights()) == before


@pytest.mark.parametrize(
    "name,value",
    [
        ("r", 2),
        ("lora_alpha", 32),
        ("use_rslora", True),
        ("target_modules", ["q_proj"]),
    ],
)
def test_adapter_checkpoint_rejects_other_adapter_settings(tmp_path, name, value):
    from plato.config import Config
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer

    directory = create_tiny_qwen3(tmp_path / "model")
    with configure_environment(reference_config(directory)):
        trainer = Trainer(model=Model.get())
        trainer.save_model("saved.safetensors", str(tmp_path))
        trainer.load_model("saved.safetensors", str(tmp_path))
        assert Config().parameters.lora.get(name) != value
        Config().parameters.lora[name] = value
        with pytest.raises(ValueError, match=f"adapter checkpoint has {name}"):
            Trainer(model=Model.get()).load_model("saved.safetensors", str(tmp_path))


def test_worker_cleanup_removes_every_file_of_the_adapter_checkpoint(tmp_path):
    from plato.config import Config
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer
    from plato.utils.checkpoint_paths import checkpoint_name

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    with configure_environment(config, runtime_root=tmp_path):
        trainer = Trainer(model=Model.get())
        trainer.set_client_id(1)
        root = tmp_path / "models"
        trainer.save_model()
        kept = {path.name for path in root.iterdir()}
        trainer.save_model(
            checkpoint_name(
                Config().trainer.model_name,
                1,
                Config().params["run_id"],
                suffix=".safetensors",
            )
        )
        assert len(list(root.iterdir())) > len(kept)
        trainer.pause_training()
        assert {path.name for path in root.iterdir()} == kept
        # A saved adapter still needs its own metadata file.
        trainer.load_model()


def test_peft_cpu_payload_snapshot_and_adapter_epoch_snapshot_are_independent(tmp_path):
    from plato.algorithms.lora import Algorithm
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer
    from tests.test_utils.qwen3 import frozen_digest, tensor_digest

    directory = create_tiny_qwen3(tmp_path / "model")
    with configure_environment(reference_config(directory)):
        trainer = Trainer(model=Model.get())
        algorithm = Algorithm(trainer)
        payload = algorithm.extract_weights()
        payload_before = tensor_digest(payload)
        base_before = frozen_digest(trainer.model)
        trainer.save_model("1_1_1.0.safetensors")
        with torch.no_grad():
            for parameter in trainer.require_model().parameters():
                if parameter.requires_grad:
                    parameter.add_(0.1)
        assert tensor_digest(payload) == payload_before
        active_before = tensor_digest(algorithm.extract_weights())
        # A request at time 0 comes before the first epoch has ended.
        for requested_time in (2.0, 0.0):
            snapshot = trainer.obtain_model_at_time(1, requested_time)
            assert tensor_digest(algorithm.extract_weights(snapshot)) == payload_before
            assert tensor_digest(algorithm.extract_weights()) == active_before
            assert (
                frozen_digest(snapshot) == frozen_digest(trainer.model) == base_before
            )


def _expanded_tokenizer_config(tmp_path):
    from transformers import AutoTokenizer

    directory = create_tiny_qwen3(tmp_path / "model")
    tokenizer = AutoTokenizer.from_pretrained(directory)
    assert tokenizer is not None
    tokenizer.add_tokens([f"added-token-{index}" for index in range(128)])
    tokenizer.add_special_tokens({"pad_token": "<new-pad>"})
    tokenizer.save_pretrained(tmp_path / "expanded-tokenizer")
    config = reference_config(directory)
    config["trainer"]["tokenizer_name"] = str(tmp_path / "expanded-tokenizer")
    return config, tokenizer


def test_lora_keeps_base_embeddings_with_extra_tokens_and_new_padding(tmp_path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from plato.algorithms.lora import Algorithm
    from plato.models.huggingface import Model
    from plato.serialization.safetensor import deserialize_tree
    from plato.trainers.huggingface import Trainer
    from plato.utils.checkpoint_paths import checkpoint_name

    config, tokenizer = _expanded_tokenizer_config(tmp_path)
    name = config["trainer"]["model_name"]
    with configure_environment(config, runtime_root=tmp_path):
        model = Model.get()
        size = model.get_input_embeddings().num_embeddings
        assert tokenizer.pad_token_id >= size
        trainer = Trainer(model=model)
        assert model.get_input_embeddings().num_embeddings == size
        batch, labels = trainer._collate_wrapper(
            [{"input_ids": [1, 3, 4]}, {"input_ids": [3, 1]}]
        )
        assert batch["input_ids"].tolist() == [[1, 3, 4], [3, 1, 0]]
        assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
        assert labels is not None
        assert labels.tolist() == [[1, 3, 4], [3, 1, -100]]
        assert torch.isfinite(model(**batch, labels=labels).loss)

        payload = Algorithm(trainer).extract_weights()
        assert payload and all("lora_" in key for key in payload)
        trainer.set_client_id(0)
        trainer.save_model()
        root = tmp_path / "models"
        checkpoint = root / checkpoint_name(name, suffix=".safetensors")
        saved = deserialize_tree(checkpoint.read_bytes())
        assert saved and all("lora_" in key for key in saved)
        export = root / checkpoint_name(name, suffix=".adapter")
        base = AutoModelForCausalLM.from_pretrained(name)
        restored = PeftModel.from_pretrained(base, str(export))
        model.eval()
        torch.testing.assert_close(restored(**batch).logits, model(**batch).logits)


@pytest.mark.parametrize("field", ["input_ids", "labels"])
def test_lora_rejects_unrepresentable_tokens_before_forward(tmp_path, field):
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer

    config, tokenizer = _expanded_tokenizer_config(tmp_path)
    with configure_environment(config):
        trainer = Trainer(model=Model.get())
        row = {"input_ids": [1, 3], "labels": [1, 3]}
        row[field][-1] = tokenizer.convert_tokens_to_ids("added-token-127")
        with pytest.raises(ValueError, match="LoRA.*token ID.*tokenizer"):
            trainer._collate_wrapper([row])


def test_configured_seed_reproduces_actual_lora_initialization(tmp_path):
    from plato.algorithms.lora import Algorithm
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer
    from tests.test_utils.qwen3 import tensor_digest

    directory = create_tiny_qwen3(tmp_path / "model")
    with configure_environment(reference_config(directory)):
        first = Algorithm(Trainer(model=Model.get())).extract_weights()
        torch.manual_seed(999)
        second = Algorithm(Trainer(model=Model.get())).extract_weights()
        assert tensor_digest(first) == tensor_digest(second)


def test_supplied_preexpanded_peft_model_preserves_embedding_snapshots_and_logits(
    tmp_path,
    monkeypatch,
):
    from plato.algorithms.lora import Algorithm
    from plato.models.huggingface import Model
    from plato.serialization.safetensor import deserialize_tree
    from plato.trainers.huggingface import Trainer
    from tests.test_utils.qwen3 import tensor_digest

    config, tokenizer = _expanded_tokenizer_config(tmp_path)
    with configure_environment(config):
        model = Model.get()
        original_vocabulary = model.config.vocab_size
        assert len(tokenizer) > original_vocabulary
        # The caller already resized the model and changed model.config.vocab_size.
        # Trainer must compare with its independently pinned original AutoConfig.
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        trainer = Trainer(model=model)
        assert trainer.config.vocab_size == original_vocabulary
        assert model.config.vocab_size == len(tokenizer)
        algorithm = Algorithm(trainer)

        def forbidden(*args, **kwargs):
            pytest.fail("Embedding export must not reload an unpinned base config.")

        monkeypatch.setattr(type(model.config), "from_pretrained", forbidden)
        payload = algorithm.extract_weights()
        before = tensor_digest(payload)
        assert any(key.endswith("embed_tokens.weight") for key in payload)
        assert any(key.endswith("lm_head.weight") for key in payload)
        trainer.save_model("preexpanded.safetensors", str(tmp_path))
        saved = deserialize_tree((tmp_path / "preexpanded.safetensors").read_bytes())
        assert any(key.endswith("embed_tokens.weight") for key in saved)
        assert any(key.endswith("lm_head.weight") for key in saved)
        model.eval()
        inputs = torch.tensor([[1, len(tokenizer) - 1, 4]])
        with torch.no_grad():
            expected = model(input_ids=inputs).logits.detach().clone()
            model.get_input_embeddings().weight[-1].add_(0.5)
            model.get_output_embeddings().weight[-1].add_(0.3)
        assert tensor_digest(payload) == before
        with torch.no_grad():
            assert not torch.allclose(model(input_ids=inputs).logits, expected)
        algorithm.load_weights(payload)
        with torch.no_grad():
            torch.testing.assert_close(
                model(input_ids=inputs).logits, expected, rtol=0, atol=0
            )
            model.get_input_embeddings().weight[-1].add_(0.5)
            model.get_output_embeddings().weight[-1].add_(0.3)
        trainer.load_model("preexpanded.safetensors", str(tmp_path))
        with torch.no_grad():
            torch.testing.assert_close(
                model(input_ids=inputs).logits, expected, rtol=0, atol=0
            )
