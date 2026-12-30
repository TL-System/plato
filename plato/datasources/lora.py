"""
LoRA-friendly datasource built on HuggingFace datasets.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from plato.config import Config
from plato.datasources import base
from plato.utils.huggingface import (
    artifact_identity,
    dataset_kwargs,
    missing_split,
    pretrained_kwargs,
)


class DataSource(base.DataSource):
    """
    A datasource that tokenizes HuggingFace text datasets for LoRA fine-tuning.

    Configuration (data section):
        dataset_name: Name on HuggingFace hub.
        dataset_config: Optional dataset subset/config name.
        dataset_revision: Optional immutable hub revision.
        data_files: Optional split-to-local-JSON-path mapping (dataset_name="json").
        train_split: Dataset split for training (default ``"train"``).
        validation_split: Dataset split for tests (default ``"validation"``). It can
            be missing if nothing is tested with it.
        text_field: Field containing raw text (default ``"text"``).
        max_length: Token sequence length (default 128).
        shuffle_seed: Seed for deterministic shuffling (default 42).

    A source with files of its own for each client passes them as `data_files`.
    """

    def __init__(self, data_files: Mapping[str, Any] | None = None, **kwargs):
        super().__init__()

        data_cfg = Config().data
        dataset_name = data_cfg.dataset_name
        train_split = getattr(data_cfg, "train_split", "train")
        val_split = getattr(data_cfg, "validation_split", "validation")
        text_field = getattr(data_cfg, "text_field", "text")
        max_length = getattr(data_cfg, "max_length", 128)
        shuffle_seed = getattr(data_cfg, "shuffle_seed", 42)

        logging.info("Dataset: %s", dataset_name)

        dataset = load_dataset(dataset_name, **dataset_kwargs(data_cfg, data_files))

        identity = artifact_identity()
        tokenizer_name = identity["tokenizer_name"]
        tokenizer_kwargs = pretrained_kwargs(
            revision=identity["tokenizer_revision"],
            cache_dir=Config().params["data_path"] + "/huggingface",
        )
        tokenizer: Any = AutoTokenizer.from_pretrained(
            tokenizer_name, **tokenizer_kwargs
        )

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer

        def tokenize_function(examples: dict[str, list[str]]):
            return tokenizer(
                examples[text_field],
                max_length=max_length,
                truncation=True,
                return_attention_mask=True,
            )

        def prepare(name: str):
            if name not in dataset:
                return None
            rows = (
                dataset[name]
                .map(
                    tokenize_function,
                    batched=True,
                    remove_columns=dataset[name].column_names,
                )
                .filter(lambda row: len(row["input_ids"]) >= 2)
            )
            if not rows:
                raise ValueError(
                    f"LoRA split '{name}' has no rows with at least two tokens."
                )
            return rows.shuffle(seed=shuffle_seed)

        self.trainset = prepare(train_split)
        self.testset = prepare(val_split)
        self.missing_trainset = missing_split(dataset, train_split, "data.train_split")
        self.missing_testset = missing_split(
            dataset, val_split, "data.validation_split"
        )
