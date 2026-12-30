"""Artifact identity and adapter state for Plato's Hugging Face integrations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeGuard

from plato.config import Config

if TYPE_CHECKING:
    from peft import PeftModel
    from torch import Tensor


def artifact_identity(model_name: str | None = None) -> dict[str, str]:
    """Resolve model/tokenizer repositories and their independent revisions."""
    trainer = Config().trainer
    model_name = model_name or trainer.model_name
    model_revision = getattr(trainer, "model_revision", None) or "main"
    tokenizer_name = getattr(trainer, "tokenizer_name", None) or model_name
    tokenizer_revision = getattr(trainer, "tokenizer_revision", None)
    if not tokenizer_revision:
        tokenizer_revision = model_revision if tokenizer_name == model_name else "main"
    return {
        "model_name": model_name,
        "model_revision": model_revision,
        "tokenizer_name": tokenizer_name,
        "tokenizer_revision": tokenizer_revision,
    }


def pretrained_kwargs(*, revision: str, cache_dir: str | None) -> dict[str, Any]:
    """Use supported Transformers arguments without permitting remote code."""
    kwargs: dict[str, Any] = {
        "revision": revision,
        "cache_dir": cache_dir,
        "trust_remote_code": False,
    }
    token = getattr(getattr(Config(), "parameters", None), "huggingface_token", None)
    if isinstance(token, str) and token:
        kwargs["token"] = token
    return kwargs


def dataset_kwargs(
    data_config: Any, data_files: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Resolve optional dataset config, revision and local split files.

    The files given here take the place of `data.data_files`.
    """
    kwargs: dict[str, Any] = {}
    for config_key, argument in (
        ("dataset_config", "name"),
        ("dataset_revision", "revision"),
    ):
        value = getattr(data_config, config_key, None)
        if value is not None:
            kwargs[argument] = value
    if data_files is None:
        data_files = getattr(data_config, "data_files", None)
    if data_files is not None:
        if not isinstance(data_files, Mapping):
            raise TypeError("data_files must map split names to local files.")
        kwargs["data_files"] = dict(data_files)
    return kwargs


def missing_split(dataset: Mapping[str, Any], name: str, setting: str) -> str:
    """Name the split that is needed, and the setting that selects it."""
    available = ", ".join(sorted(map(str, dataset)))
    return (
        f"The dataset has no split '{name}' ({setting}), which this run needs. "
        f"Available splits: {available}."
    )


def is_peft_model(model: Any) -> TypeGuard[PeftModel]:
    """Recognize a PEFT wrapper without importing PEFT for ordinary models."""
    if not hasattr(model, "peft_config"):
        return False
    from peft import PeftModel

    return isinstance(model, PeftModel)


def adapter_save_embeddings(model: Any) -> bool:
    """Preserve resized/targeted embeddings without PEFT's unpinned hub lookup."""
    if getattr(model, "plato_save_embedding_layers", False):
        return True
    config = getattr(model, "active_peft_config", None)
    targets = getattr(config, "target_modules", None)
    if not targets:
        return False
    # This is the same local target test PEFT uses for its embedding export.
    from peft.tuners.tuners_utils import match_target_against_key
    from peft.utils.other import EMBEDDING_LAYER_NAMES

    if not isinstance(targets, str):
        return any(name in targets for name in EMBEDDING_LAYER_NAMES)
    return any(
        name.rsplit(".", 1)[-1] in EMBEDDING_LAYER_NAMES
        and match_target_against_key(targets, name)
        for name, _ in model.named_modules()
    )


def adapter_state(model: Any, *, for_exchange: bool = False) -> dict[str, Tensor]:
    """Read the adapter with PEFT's checkpoint names or Plato's shorter wire names."""
    from peft import get_peft_model_state_dict

    if not is_peft_model(model):
        raise ValueError("fedavg_lora requires a PEFT model with a LoRA adapter.")
    return get_peft_model_state_dict(
        model.base_model if for_exchange else model,
        save_embedding_layers=adapter_save_embeddings(model),
    )


def load_adapter_state(
    model: Any, state: Mapping[str, Tensor], *, for_exchange: bool = False
) -> None:
    """Check the entire adapter before PEFT can change any parameters."""
    from peft import set_peft_model_state_dict
    from torch import Tensor

    expected = adapter_state(model, for_exchange=for_exchange)
    if not isinstance(state, Mapping) or state.keys() != expected.keys():
        raise ValueError(
            "LoRA adapter parameter names do not match the model. "
            "Check [parameters.lora] on the client and server."
        )
    for name, tensor in state.items():
        if not isinstance(tensor, Tensor) or tensor.shape != expected[name].shape:
            raise ValueError(f"LoRA adapter shape mismatch for {name}.")
    set_peft_model_state_dict(model.base_model if for_exchange else model, dict(state))


def adapter_settings(model: PeftModel) -> dict[str, Any]:
    """Match PEFT's export settings without changing the live training config."""
    settings = model.active_peft_config.to_dict()
    settings["inference_mode"] = True
    if settings["task_type"] is None:
        base = type(model.get_base_model())
        settings["auto_mapping"] = {
            "base_model_class": base.__name__,
            "parent_library": base.__module__,
        }
    return {
        key: list(value) if isinstance(value, set) else value
        for key, value in sorted(settings.items())
    }
