"""
A data source for the HuggingFace datasets.

For more information about the HuggingFace datasets, refer to:

https://huggingface.co/docs/datasets/quicktour.html
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from datasets import load_dataset, load_from_disk
from transformers import (
    AutoConfig,
    AutoTokenizer,
    HfArgumentParser,
    TrainingArguments,
    testing_utils,
)
from transformers.utils import logging as hf_logging

from plato.config import Config
from plato.datasources import base
from plato.utils.huggingface import (
    artifact_identity,
    dataset_kwargs,
    missing_split,
    pretrained_kwargs,
)


def _sanitize_cache_component(value: Any) -> str:
    """Return a filesystem-friendly cache path component."""
    if value is None:
        return "none"
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return normalized or "default"


def _local_file_identity(path: str) -> dict[str, str]:
    """Hash a local input in bounded memory, including its resolved path."""
    resolved = Path(path).resolve()
    with resolved.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"path": str(resolved), "sha256": digest}


def _dataset_cache_path(
    data_path: str,
    *,
    dataset_name: str,
    dataset_config: Any,
    preprocessing_mode: str,
    train_split: str,
    validation_split: str,
    dataset_revision: str | None = None,
    data_files: Mapping[str, Any] | None = None,
) -> str:
    """Build a stable cache path for the raw downloaded dataset."""
    signature = "|".join(
        [
            str(dataset_name),
            str(dataset_config),
            preprocessing_mode,
            train_split,
            validation_split,
        ]
    )
    if dataset_revision is not None:
        signature += "|revision=" + dataset_revision
    if data_files is not None:
        identities = {}
        for split, files in sorted(data_files.items()):
            paths = [files] if isinstance(files, str) else files
            identities[split] = [_local_file_identity(path) for path in paths]
        signature += "|files=" + json.dumps(identities, sort_keys=True)
    digest = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12]
    prefix = "__".join(
        [
            _sanitize_cache_component(dataset_name),
            _sanitize_cache_component(dataset_config),
            _sanitize_cache_component(preprocessing_mode),
            _sanitize_cache_component(train_split),
            _sanitize_cache_component(validation_split),
        ]
    )
    return os.path.join(data_path, f"{prefix}__{digest}")


def _has_answer(messages: Any) -> bool:
    """Whether a conversation can teach the model to answer."""
    # Whatever is no list gets its error where the conversation is used.
    return not isinstance(messages, list) or any(
        message.get("role") == "assistant" for message in messages
    )


def _coerce_token_sequence(value: Any, *, field_name: str) -> list[int]:
    """Normalize tokenizer outputs into a flat list of token ids."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    elif isinstance(value, tuple):
        value = list(value)

    if isinstance(value, list) and value and isinstance(value[0], list):
        if len(value) != 1:
            raise TypeError(
                f"Expected a single token sequence for '{field_name}', got {len(value)} sequences."
            )
        value = value[0]

    if not isinstance(value, list):
        raise TypeError(
            f"Expected '{field_name}' to be a token sequence, got {type(value)}."
        )

    tokens: list[int] = []
    for token in value:
        try:
            tokens.append(int(cast(Any, token)))
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Expected '{field_name}' to contain token ids, got {type(token)}."
            ) from exc
    return tokens


def _normalize_chat_template_output(
    rendered: Any,
) -> tuple[list[int], list[int] | None]:
    """Handle tokenizers that return either raw ids or a mapping payload."""
    attention_mask = None
    input_ids_source = rendered

    if isinstance(rendered, Mapping):
        if "input_ids" not in rendered:
            raise KeyError(
                "Chat template tokenization output must include 'input_ids'."
            )
        input_ids_source = rendered["input_ids"]
        if "attention_mask" in rendered:
            attention_mask = _coerce_token_sequence(
                rendered["attention_mask"],
                field_name="attention_mask",
            )

    input_ids = _coerce_token_sequence(input_ids_source, field_name="input_ids")

    if attention_mask is not None and len(attention_mask) != len(input_ids):
        raise ValueError(
            "Chat template output produced mismatched input_ids and attention_mask lengths."
        )

    return input_ids, attention_mask


class DataSource(base.DataSource):
    """A data source for HuggingFace datasets supporting multiple preprocessing modes."""

    def __init__(self, data_files: Mapping[str, Any] | None = None, **kwargs):
        super().__init__()

        data_cfg = Config().data
        dataset_name = data_cfg.dataset_name
        dataset_config = getattr(data_cfg, "dataset_config", None)
        train_split_name = getattr(data_cfg, "train_split", "train")
        requested_validation_split = getattr(data_cfg, "validation_split", "validation")
        preprocessing_mode = getattr(data_cfg, "preprocessing_mode", "corpus_lm")

        logging.info("Dataset: %s", dataset_name)
        load_kwargs = dataset_kwargs(data_cfg, data_files)

        saved_data_path = _dataset_cache_path(
            Config().params["data_path"],
            dataset_name=dataset_name,
            dataset_config=dataset_config,
            preprocessing_mode=preprocessing_mode,
            train_split=train_split_name,
            validation_split=requested_validation_split,
            dataset_revision=load_kwargs.get("revision"),
            data_files=load_kwargs.get("data_files"),
        )

        if os.path.exists(saved_data_path):
            self.dataset = load_from_disk(saved_data_path)
        else:
            self.dataset = load_dataset(dataset_name, **load_kwargs)
            save_to_disk = getattr(self.dataset, "save_to_disk", None)
            if callable(save_to_disk):
                save_to_disk(saved_data_path)

        parser = HfArgumentParser(cast(Any, TrainingArguments))
        (self.training_args,) = parser.parse_args_into_dataclasses(
            args=["--output_dir=/tmp", "--report_to=none"]
        )
        self.training_args = cast(TrainingArguments, self.training_args)

        identity = artifact_identity()
        config_kwargs = pretrained_kwargs(
            revision=identity["model_revision"],
            cache_dir=Config().params["model_path"],
        )
        tokenizer_kwargs = pretrained_kwargs(
            revision=identity["tokenizer_revision"],
            cache_dir=Config().params["data_path"],
        )
        tokenizer_kwargs["use_fast"] = True

        self.config = AutoConfig.from_pretrained(
            identity["model_name"], **config_kwargs
        )
        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            identity["tokenizer_name"],
            config=self.config,
            **tokenizer_kwargs,
        )
        self.tok_logger = hf_logging.get_logger("transformers.tokenization_utils_base")

        self.preprocessing_mode = str(preprocessing_mode)
        self.text_column_name = getattr(data_cfg, "text_field", "text")
        self.messages_field = getattr(data_cfg, "messages_field", "messages")
        self.label_strategy = getattr(data_cfg, "label_strategy", "assistant_only")
        self.max_seq_length = getattr(data_cfg, "max_seq_length", None)
        self.pack_sequences = getattr(data_cfg, "pack_sequences", False)
        self.preprocess_num_proc = getattr(data_cfg, "preprocessing_num_proc", 4)
        self.block_size = getattr(data_cfg, "block_size", 128)
        self.saved_data_path = saved_data_path

        if not isinstance(self.dataset, Mapping):
            raise TypeError(
                "HuggingFace datasource expects a dataset mapping keyed by split name."
            )
        dataset_mapping = cast(Mapping[str, Any], self.dataset)
        self.train_split_name = train_split_name
        self.validation_split_name = requested_validation_split
        if requested_validation_split == "validation" and (
            "validation" not in dataset_mapping and "test" in dataset_mapping
        ):
            self.validation_split_name = "test"
        self.missing_trainset = missing_split(
            dataset_mapping, train_split_name, "data.train_split"
        )
        self.missing_testset = missing_split(
            dataset_mapping, requested_validation_split, "data.validation_split"
        )

        if train_split_name in dataset_mapping:
            self.trainset = self.preprocess_split(dataset_mapping[train_split_name])
        if (
            self.preprocessing_mode == "corpus_lm"
            and self.trainset is not None
            and not self.trainset
        ):
            raise ValueError(
                f"Corpus packing produced no training blocks of {self.block_size} "
                "tokens. Each map batch drops its incomplete block, so several "
                "processes can leave a small corpus with none. Try "
                "preprocessing_num_proc = 1 or a smaller block_size."
            )
        if self.validation_split_name in dataset_mapping:
            self.testset = self.preprocess_split(
                dataset_mapping[self.validation_split_name]
            )

    @staticmethod
    def input_shape():
        """Returns the input shape of the dataset, useful for building
        a TF model."""
        raise ValueError("Not implemented.")

    def tokenize_function(self, examples):
        """Using the tokenizer from AutoTokenizer to tokenize the text."""
        with testing_utils.CaptureLogger(self.tok_logger) as cl:
            output = self.tokenizer(examples[self.text_column_name])
        if "Token indices sequence length is longer than the" in cl.out:
            self.tok_logger.warning(
                "^^^^^^^^^^^^^^^^ Please ignore the warning above - this long input will be "
                "chunked into smaller bits before being passed to the model."
            )
        return output

    def group_texts(self, examples):
        """Concatenate texts then split them into language-modeling blocks."""
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        total_length = (total_length // self.block_size) * self.block_size

        result = {
            k: [
                t[i : i + self.block_size]
                for i in range(0, total_length, self.block_size)
            ]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    def preprocess_split(self, dataset_split):
        """Dispatch preprocessing according to the configured mode."""
        if self.preprocessing_mode == "corpus_lm":
            return self.preprocess_corpus_lm(dataset_split)
        if self.preprocessing_mode == "chat_sft":
            return self.preprocess_chat_sft(dataset_split)
        raise ValueError(
            f"Unsupported HuggingFace preprocessing mode: {self.preprocessing_mode}"
        )

    def preprocess_corpus_lm(self, dataset_split):
        """Tokenize and group a plain-text corpus for causal language modeling."""
        training_args = cast(TrainingArguments, self.training_args)
        with training_args.main_process_first(desc="dataset map tokenization"):
            tokenized_datasets = dataset_split.map(
                self.tokenize_function,
                batched=True,
                num_proc=self.preprocess_num_proc,
                remove_columns=dataset_split.column_names,
                load_from_cache_file=True,
                desc="Running tokenizer on dataset",
            )

        configured_block_size = getattr(Config().data, "block_size", None)
        block_size = (
            configured_block_size
            if configured_block_size is not None
            else self.block_size
        )
        block_size = int(block_size)
        if block_size > 1024:
            logging.warning(
                "The configured block size %s is very large. Picking 1024 instead.",
                block_size,
            )
            block_size = 1024
        self.block_size = block_size

        with training_args.main_process_first(desc="grouping texts together"):
            lm_datasets = tokenized_datasets.map(
                self.group_texts,
                batched=True,
                num_proc=self.preprocess_num_proc,
                load_from_cache_file=True,
                desc=f"Grouping texts in chunks of {self.block_size}",
            )

        return lm_datasets

    def _chat_max_seq_length(self) -> int:
        """Resolve the effective max sequence length for chat SFT examples."""
        configured = self.max_seq_length
        if configured is not None:
            return int(configured)

        tokenizer_limit = getattr(self.tokenizer, "model_max_length", 1024)
        if not isinstance(tokenizer_limit, int) or tokenizer_limit <= 0:
            return 1024
        return min(tokenizer_limit, 1024)

    def _build_chat_labels(
        self, messages: list[dict[str, Any]], input_ids: list[int]
    ) -> list[int]:
        """Build labels for chat SFT according to the configured label strategy."""
        if self.label_strategy == "full_sequence":
            return list(input_ids)
        if self.label_strategy != "assistant_only":
            raise ValueError(f"Unsupported chat label strategy: {self.label_strategy}")

        labels = [-100] * len(input_ids)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        start = 0
        for index, message in enumerate(messages, start=1):
            is_assistant = message.get("role") == "assistant"
            end = len(input_ids)
            if index < len(messages):
                if not is_assistant and messages[index].get("role") != "assistant":
                    continue
                rendered = self.tokenizer.apply_chat_template(
                    messages[:index], tokenize=True, add_generation_prompt=False
                )
                prefix, _ = _normalize_chat_template_output(rendered)
                # Phi closes every rendering with EOS, even a partial conversation.
                if (
                    prefix[-1:] == input_ids[-1:] == [eos]
                    and prefix != input_ids[: len(prefix)]
                ):
                    prefix.pop()
                end = len(prefix)
                if end < start or prefix != input_ids[:end]:
                    name = getattr(self.tokenizer, "name_or_path", None)
                    raise ValueError(
                        f"Chat template for {name or type(self.tokenizer).__name__} "
                        "rewrites conversation history. Cannot safely determine "
                        "assistant_only labels."
                    )
            if is_assistant:
                labels[start:end] = input_ids[start:end]
            start = end
        return labels

    def preprocess_chat_sft(self, dataset_split):
        """Tokenize conversations only when the sampler requests their rows."""
        if self.pack_sequences:
            raise NotImplementedError(
                "chat_sft preprocessing does not support pack_sequences=true."
            )
        if not hasattr(self.tokenizer, "apply_chat_template"):
            raise AttributeError(
                "Tokenizer must expose apply_chat_template() for chat_sft preprocessing."
            )

        if self.label_strategy == "assistant_only":
            answered = dataset_split.filter(
                _has_answer, input_columns=[self.messages_field]
            )
            if unanswered := len(dataset_split) - len(answered):
                logging.warning(
                    "Left out %d of %d conversations without a message of the "
                    "assistant. They have nothing to learn or to test.",
                    unanswered,
                    len(dataset_split),
                )
                dataset_split = answered

        return dataset_split.with_transform(
            self._tokenize_chat_batch, columns=[self.messages_field]
        )

    def _tokenize_chat_batch(
        self, batch: dict[str, Any]
    ) -> dict[str, list[list[int]]]:
        max_length = self._chat_max_seq_length()
        result: dict[str, list[list[int]]] = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }
        for messages in batch[self.messages_field]:
            if not isinstance(messages, list):
                raise TypeError(
                    f"Expected a list of messages under '{self.messages_field}'."
                )

            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
            )
            input_ids, attention_mask = _normalize_chat_template_output(rendered)
            labels = self._build_chat_labels(messages, input_ids)

            if attention_mask is None:
                attention_mask = [1] * len(input_ids)
            result["input_ids"].append(input_ids[-max_length:])
            result["attention_mask"].append(attention_mask[-max_length:])
            result["labels"].append(labels[-max_length:])
        return result
