"""Revision propagation and cache identity across the maintained HF loaders."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from plato.config import Config
from plato.utils.huggingface import artifact_identity
from tests.integration.utils import configure_environment
from tests.test_utils.qwen3 import create_tiny_qwen3, reference_config


@pytest.mark.parametrize(
    "override,explicit,expected",
    [
        (None, None, "model-pin"),
        ("other-tokenizer", None, "main"),
        ("other-tokenizer", "tokenizer-pin", "tokenizer-pin"),
    ],
)
def test_tokenizer_revision_follows_only_same_model_repository(
    temp_config,
    override,
    explicit,
    expected,
):
    config = Config()
    config.trainer.model_name = "model"
    config.trainer.model_revision = "model-pin"
    config.trainer.tokenizer_name = override
    config.trainer.tokenizer_revision = explicit
    assert artifact_identity()["tokenizer_revision"] == expected


@pytest.fixture
def loader_calls(monkeypatch):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    calls = {"config": [], "model": [], "tokenizer": []}
    for kind, loader in (
        ("config", AutoConfig),
        ("model", AutoModelForCausalLM),
        ("tokenizer", AutoTokenizer),
    ):
        original = loader.from_pretrained

        def spy(*args, _kind=kind, _original=original, **kwargs):
            calls[_kind].append(kwargs.copy())
            return _original(*args, **kwargs)

        monkeypatch.setattr(loader, "from_pretrained", spy)
    return calls


def test_all_hf_loaders_propagate_exact_revisions_with_real_local_artifacts(
    tmp_path, loader_calls
):
    from plato.datasources.huggingface import DataSource as CorpusDataSource
    from plato.datasources.lora import DataSource as LoRADataSource
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer

    directory = create_tiny_qwen3(tmp_path / "model")
    config = reference_config(directory)
    config["trainer"]["model_revision"] = "model-pin"
    config["trainer"]["tokenizer_revision"] = "tokenizer-pin"
    config["data"]["block_size"] = 16
    calls = loader_calls
    with configure_environment(config) as cfg:
        # Datasets 5 creates a process pool even for one worker.
        cfg.data.preprocessing_num_proc = None
        model = Model.get()
        Trainer(model=model)
        LoRADataSource()
        CorpusDataSource()
    assert len(calls["model"]) == 1
    assert calls["model"][0].get("use_kernels") is False
    # LoRA's AutoTokenizer also resolves its own config at the tokenizer pin.
    assert sorted(call["revision"] for call in calls["config"]) == [
        "model-pin",
        "model-pin",
        "model-pin",
        "tokenizer-pin",
    ]
    assert len(calls["tokenizer"]) == 3
    for kind, revision in (("model", "model-pin"), ("tokenizer", "tokenizer-pin")):
        for call in calls[kind]:
            assert call["revision"] == revision
            assert call["trust_remote_code"] is False
            assert "use_auth_token" not in call


def test_split_loaders_share_model_and_tokenizer_policy(
    tmp_path, monkeypatch, loader_calls
):
    examples = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples / "split_learning/llm_split_learning"))
    models = importlib.import_module("split_learning_llm_model")
    training = importlib.import_module("split_learning_trainer")
    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    config["parameters"] = {
        "model": {"cut_layer": 1, "transformer_module_name": "model.layers"},
        "huggingface_token": "fixture",
    }
    with configure_environment(config):
        trainer = SimpleNamespace(model=models.ServerModel())
        training.LLMTokenizerCallback().on_trainer_initialized(trainer)
    assert trainer.tokenizer is not None
    assert len(loader_calls["model"]) == 2
    assert all(call["use_kernels"] is False for call in loader_calls["model"])
    for calls in loader_calls.values():
        for call in calls:
            assert "use_auth_token" not in call
            assert call["token"] == "fixture"


def test_pinned_model_loader_failure_never_retries_main(temp_config, monkeypatch):
    from plato.models.huggingface import AutoConfig, AutoModelForCausalLM, Model

    config = Config()
    config.trainer.model_name = "missing-pinned-model"
    config.trainer.model_revision = "missing-revision"
    calls = []

    def unavailable(name, **kwargs):
        calls.append((name, kwargs["revision"]))
        raise OSError("Pinned config is unavailable")

    def forbidden(*args, **kwargs):
        pytest.fail("Weight loading must not run after pinned config failure.")

    monkeypatch.setattr(AutoConfig, "from_pretrained", unavailable)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", forbidden)
    with pytest.raises(OSError, match="Pinned config is unavailable"):
        Model.get()
    assert calls == [("missing-pinned-model", "missing-revision")]


def test_full_fine_tuning_loads_bfloat16_checkpoint_in_float32(tmp_path):
    from transformers import AutoModelForCausalLM

    from plato.models.huggingface import Model

    directory = create_tiny_qwen3(tmp_path / "model")
    checkpoint = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16)
    checkpoint.save_pretrained(directory)
    config = reference_config(directory)
    config["algorithm"]["type"] = "fedavg"
    del config["parameters"]["lora"]
    del config["trainer"]["model_dtype"]
    with configure_environment(config):
        model = Model.get()
    assert {p.dtype for p in model.parameters() if p.requires_grad} == {torch.float32}


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_full_fine_tuning_rejects_lower_precision(tmp_path, dtype):
    from plato.models.huggingface import Model

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    config["algorithm"]["type"] = "fedavg"
    del config["parameters"]["lora"]
    config["trainer"]["model_dtype"] = dtype
    with configure_environment(config), pytest.raises(
        ValueError, match=r"model_dtype.*float32.*\[parameters.lora\]"
    ):
        Model.get()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_lora_keeps_only_frozen_weights_in_lower_precision(tmp_path, dtype):
    from plato.models.huggingface import Model

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    config["trainer"]["model_dtype"] = dtype
    with configure_environment(config):
        model = Model.get()
    assert {p.dtype for p in model.parameters() if p.requires_grad} == {torch.float32}
    assert any(p.dtype == getattr(torch, dtype) for p in model.parameters())


def test_lora_with_trainable_output_head_keeps_forward_pass_in_float32(tmp_path):
    from plato.models.huggingface import Model

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    config["trainer"]["model_dtype"] = "bfloat16"
    config["parameters"]["lora"]["modules_to_save"] = ["lm_head"]
    with configure_environment(config):
        model = Model.get()
    assert {p.dtype for p in model.parameters() if p.requires_grad} == {torch.float32}
    assert model(input_ids=torch.tensor([[1, 2]])).logits.dtype == torch.float32


def test_pinned_tokenizer_failure_never_retries_main(tmp_path, monkeypatch):
    from plato.datasources.lora import AutoTokenizer, DataSource

    directory = create_tiny_qwen3(tmp_path / "model")
    config = reference_config(directory)
    config["trainer"]["tokenizer_revision"] = "missing-revision"
    calls = []

    def unavailable(name, **kwargs):
        calls.append(kwargs["revision"])
        raise OSError("Pinned tokenizer is unavailable")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", unavailable)
    with (
        configure_environment(config),
        pytest.raises(OSError, match="Pinned tokenizer"),
    ):
        DataSource()
    assert calls == ["missing-revision"]


def test_lora_collator_pads_only_to_batch_length_and_masks_shifted_targets(tmp_path):
    from plato.datasources.lora import DataSource
    from plato.trainers.huggingface import HuggingFaceCollateWrapper

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    with configure_environment(config):
        data = DataSource()
        data.tokenizer.padding_side = "left"
        rows = sorted(data.get_test_set(), key=lambda row: len(row["input_ids"]))
        batch, labels = HuggingFaceCollateWrapper(data.tokenizer)(rows)

    assert data.tokenizer.padding_side == "left"
    short, long = (row["input_ids"] for row in rows)
    assert len(short) < len(long) < config["data"]["max_length"]
    padding = len(long) - len(short)
    assert batch["attention_mask"][0].tolist() == [1] * len(short) + [0] * padding
    assert labels is not None
    assert labels[:, 1:].tolist() == [short[1:] + [-100] * padding, long[1:]]


def test_lora_drops_rows_without_next_token_targets_from_both_splits(tmp_path):
    from plato.datasources.lora import DataSource

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    rows = tmp_path / "rows.json"
    rows.write_text('[{"text":""},{"text":"The"},{"text":"The baker"}]')
    config["data"]["data_files"] = {"train": str(rows), "validation": str(rows)}
    with configure_environment(config):
        data = DataSource()
        for split in (data.get_train_set(), data.get_test_set()):
            assert [len(row["input_ids"]) for row in split] == [2]


@pytest.mark.parametrize("split", ["train", "validation"])
def test_lora_rejects_split_without_next_token_targets(tmp_path, split):
    from plato.datasources.lora import DataSource

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    rows = tmp_path / "rows.json"
    rows.write_text('[{"text":""},{"text":"The"}]')
    config["data"]["data_files"][split] = str(rows)
    with configure_environment(config), pytest.raises(
        ValueError, match=rf"{split}.*at least two tokens"
    ):
        DataSource()


def test_lora_perplexity_weights_only_next_token_targets(tmp_path):
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer

    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    rows = [{"input_ids": [3, 4]}, {"input_ids": [5, 5, 5, 5, 5]}]
    with configure_environment(config):
        trainer = Trainer(model=Model.get())
        separate = trainer.test_model({"batch_size": 1}, rows)
        together = trainer.test_model({"batch_size": 2}, rows)
        assert separate == pytest.approx(together)


@pytest.mark.parametrize("loader", ["datasource", "trainer"])
def test_llama_named_repository_uses_its_own_tokenizer(tmp_path, loader):
    from plato.datasources.lora import DataSource
    from plato.models.huggingface import Model
    from plato.trainers.huggingface import Trainer

    config = reference_config(create_tiny_qwen3(tmp_path / "llama-model"))
    with configure_environment(config):
        tokenizer = (
            DataSource().tokenizer
            if loader == "datasource"
            else Trainer(model=Model.get()).tokenizer
        )
        text = "The baker opened the kitchen"
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_dataset_cache_identity_includes_revision_local_path_and_content(tmp_path):
    from plato.datasources.huggingface import _dataset_cache_path

    file = tmp_path / "train.json"
    file.write_text('[{"text":"first"}]')
    kwargs: dict[str, Any] = dict(
        dataset_name="json",
        dataset_config=None,
        preprocessing_mode="corpus_lm",
        train_split="train",
        validation_split="validation",
        data_files={"train": str(file)},
    )
    first = _dataset_cache_path(str(tmp_path), dataset_revision="pin-a", **kwargs)
    assert first != _dataset_cache_path(
        str(tmp_path), dataset_revision="pin-b", **kwargs
    )
    file.write_text('[{"text":"second"}]')
    assert first != _dataset_cache_path(
        str(tmp_path), dataset_revision="pin-a", **kwargs
    )
    other = tmp_path / "other.json"
    other.write_text(file.read_text())
    changed_content = _dataset_cache_path(
        str(tmp_path), dataset_revision="pin-a", **kwargs
    )
    kwargs["data_files"] = {"train": str(other)}
    assert changed_content != _dataset_cache_path(
        str(tmp_path), dataset_revision="pin-a", **kwargs
    )


def test_pinned_dataset_does_not_accept_legacy_unpinned_cache(temp_config, monkeypatch):
    from plato.datasources import huggingface

    config = Config()
    config.data.dataset_name = "dataset"
    config.data.dataset_revision = "missing-pin"
    calls = []
    monkeypatch.setattr(
        huggingface.os.path, "exists", lambda path: path.endswith("dataset_None")
    )
    monkeypatch.setattr(
        huggingface,
        "load_from_disk",
        lambda path: pytest.fail("Unpinned legacy cache was accepted"),
    )

    def unavailable(name, **kwargs):
        calls.append(kwargs["revision"])
        raise OSError("Pinned dataset is unavailable")

    monkeypatch.setattr(huggingface, "load_dataset", unavailable)
    with pytest.raises(OSError, match="Pinned dataset"):
        huggingface.DataSource()
    assert calls == ["missing-pin"]
