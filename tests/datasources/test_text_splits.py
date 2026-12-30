"""Text data with files for each client, without a test split, or without answers."""

import json

import pytest

from plato.datasources import huggingface, lora
from tests.integration.utils import configure_environment
from tests.test_utils.qwen3 import create_tiny_qwen3, reference_config

PROVIDERS = pytest.mark.parametrize("provider", [huggingface, lora])
WORDS = "The baker opened the kitchen before sunrise and the bread was warm"


def write(path, rows):
    path.write_text(json.dumps(rows))
    return str(path)


@pytest.fixture
def text_config(tmp_path):
    """Return a configuration for both providers, with one file for each split."""
    config = reference_config(create_tiny_qwen3(tmp_path / "model"))
    config["data"] = {
        "datasource": "LoRA",
        "dataset_name": "json",
        "data_files": {"train": write(tmp_path / "train.json", [{"text": WORDS}] * 3)},
        "text_field": "text",
        "block_size": 4,
        "max_length": 16,
        "sampler": "iid",
        "partition_size": 2,
        "random_seed": 1,
    }
    return config


@PROVIDERS
def test_training_needs_no_test_split(text_config, tmp_path, provider):
    with configure_environment(text_config, runtime_root=tmp_path):
        source = provider.DataSource()
        assert len(source.get_train_set()) == source.num_train_examples() > 0
        with pytest.raises(
            RuntimeError, match=r"no split 'validation' \(data\.validation_split\)"
        ):
            source.get_test_set()


@PROVIDERS
def test_a_source_can_give_each_client_its_files(text_config, tmp_path, provider):
    class DataSource(provider.DataSource):
        def __init__(self, client_id=0, **kwargs):
            files = {
                split: write(
                    tmp_path / f"{split}-{client_id}.json",
                    [{"text": WORDS}] * (client_id + extra),
                )
                for split, extra in (("train", 0), ("validation", 2))
            }
            super().__init__(data_files=files, **kwargs)

    # One text gives one row with LoRA, and one or more blocks of four tokens here.
    with configure_environment(text_config, runtime_root=tmp_path):
        sizes = [
            (source.num_train_examples(), source.num_test_examples())
            for source in (DataSource(1), DataSource(2), DataSource(1))
        ]
        assert sizes[0] == sizes[2]
        assert sizes[1][0] == 2 * sizes[0][0] and sizes[0][1] == 3 * sizes[0][0]


def test_conversations_without_an_answer_are_left_out(text_config, tmp_path, caplog):
    question = {"role": "user", "content": "The baker"}
    answer = {"role": "assistant", "content": "the bread"}
    rows = [{"messages": m} for m in ([question, answer], [question], [question] * 2)]
    text_config["data"].update(
        data_files={
            "train": write(tmp_path / "chat.json", rows),
            "validation": write(tmp_path / "answered.json", rows[:1]),
        },
        preprocessing_mode="chat_sft",
        messages_field="messages",
        label_strategy="assistant_only",
        max_seq_length=32,
    )
    del text_config["data"]["block_size"]
    with configure_environment(text_config, runtime_root=tmp_path):
        source = huggingface.DataSource()
        assert source.num_train_examples() == source.num_test_examples() == 1
    left_out = [message for message in caplog.messages if "Left out" in message]
    assert left_out == [
        "Left out 2 of 3 conversations without a message of the assistant. "
        "They have nothing to learn or to test."
    ]
