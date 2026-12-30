"""Build both ends of each payload transfer from the sender's processors."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from plato.config import Config
from plato.registry import Registry, check_package

if TYPE_CHECKING:
    from plato.processors import base, pipeline

registered_processors: Registry[type[base.Processor]] = Registry(
    {
        name: f"plato.processors.{name}:Processor"
        for name in (
            "base",
            "model_deepcopy",
            "model_quantize",
            "model_dequantize",
            "model_compress",
            "model_quantize_qsgd",
            "model_decompress",
            "model_dequantize_qsgd",
            "structured_pruning",
            "unstructured_pruning",
            "safetensor_encode",
            "safetensor_decode",
            "model_encrypt",
            "model_decrypt",
        )
    }
)

_INVERSE = {
    "model_quantize": "model_dequantize",
    "model_quantize_qsgd": "model_dequantize_qsgd",
    "safetensor_encode": "safetensor_decode",
    "model_compress": "model_decompress",
}
# The server aggregates ciphertext. Decryption belongs to the client alone.
_SEND_ONLY = {
    "base",
    "model_deepcopy",
    "structured_pruning",
    "unstructured_pruning",
    "model_encrypt",
}
_HE = {
    "model_encrypt": "clients.outbound_processors",
    "model_decrypt": "clients.inbound_processors",
}


def _check_settings(name: str, section) -> None:
    """Check names on both sides without constructing the peer's processors."""
    if hasattr(section, "quantization_level"):
        from plato.processors.model_quantize_qsgd import check_level

        check_level(section.quantization_level)
    for setting in ("outbound_processors", "inbound_processors"):
        value = getattr(section, setting, [])
        if not isinstance(value, list):
            raise ValueError(
                f"{name}.{setting} must be a list, for example "
                f'{setting} = ["name", "another_name"], not {value!r}.'
            )
        for step in value:
            if step in ("compress", "decompress"):
                raise ValueError(
                    f'Instead of {step}, set outbound_processors = ["model_compress"] '
                    "on the sender."
                )
            if not isinstance(step, str) or step not in registered_processors:
                raise ValueError(
                    f"No such processor: {step}. "
                    f"Known processors: {', '.join(registered_processors)}"
                )
            if step in _HE:
                if _HE[step] != f"{name}.{setting}":
                    raise ValueError(f"Use {step} only in {_HE[step]}.")
                if registered_processors.is_builtin(step):
                    check_package("tenseal")


def _direction(sender: str, receiver: str) -> tuple[list[str], list[str]]:
    """Keep the codec outside the model steps and compression outside the codec."""
    source = getattr(Config(), sender)
    target = getattr(Config(), receiver)
    steps = getattr(source, "outbound_processors", [])
    written = getattr(target, "inbound_processors", None)
    setting = f"{receiver}.inbound_processors"
    outbound = [s for s in steps if s not in ("safetensor_encode", "model_compress")]
    outbound.append("safetensor_encode")
    if "model_compress" in steps:
        outbound.append("model_compress")

    # The HE server receives and broadcasts a ciphertext with its index list.
    if getattr(Config().server, "type", None) == "fedavg_he":
        for step in ("model_quantize", "model_quantize_qsgd"):
            if step in steps:
                raise ValueError(
                    f"For fedavg_he, remove {step} from {sender}.outbound_processors "
                    f"and any {_INVERSE[step]} from {setting}."
                )

    expected = []
    custom = None
    for step in reversed(outbound):
        if step in _INVERSE:
            expected.append(_INVERSE[step])
        elif step in _INVERSE.values():
            raise ValueError(f"Remove {step} from {sender}.outbound_processors.")
        elif step not in _SEND_ONLY:
            custom = step

    if "model_quantize_qsgd" in steps:
        from plato.processors.model_quantize_qsgd import DEFAULT_LEVEL

        # QSGD replaces weight tensors with packed bytes.
        for step in steps[steps.index("model_quantize_qsgd") + 1 :]:
            if step in ("model_quantize", "structured_pruning", "unstructured_pruning"):
                raise ValueError(
                    f"In {sender}.outbound_processors, put {step} before "
                    "model_quantize_qsgd."
                )
        # If both send QSGD they may choose their levels independently.
        level = getattr(source, "quantization_level", DEFAULT_LEVEL)
        if (
            "model_quantize_qsgd" not in getattr(target, "outbound_processors", [])
            and getattr(target, "quantization_level", level) != level
        ):
            raise ValueError(
                f"QSGD uses {sender}.quantization_level, so remove "
                f"{receiver}.quantization_level."
            )

    if written is None:
        if custom:
            required = [s for s in expected if s != "safetensor_decode"]
            raise ValueError(
                f"List the inverse of {custom} on the receiver or set "
                f"{setting} = {json.dumps(required)} if it needs no inverse."
            )
        return outbound, expected

    # A written list may omit decoding, but must undo every other stock step.
    inbound = written.copy()
    if "safetensor_decode" not in inbound:
        index = 1 if inbound[:1] == ["model_decompress"] else 0
        inbound.insert(index, "safetensor_decode")
    # Custom model steps, including decryption, need the unpacked payload.
    prefix = expected.index("safetensor_decode") + 1
    stock = [s for s in inbound if s in _INVERSE or s in _INVERSE.values()]
    if stock != expected or inbound[:prefix] != expected[:prefix]:
        if custom or stock != inbound:
            raise ValueError(
                f"In {setting}, use {json.dumps(expected)} in this order and "
                "put your explicit steps after safetensor_decode."
            )
        raise ValueError(f"To undo {sender}.outbound_processors, remove {setting}.")
    return outbound, inbound


def get(
    user: str, processor_kwargs=None, **kwargs
) -> tuple[pipeline.Processor, pipeline.Processor]:
    """Check both directions before launching clients, then build this side only."""
    from plato.processors import pipeline

    assert user in ("Server", "Client")
    config = Config()
    _check_settings("clients", config.clients)
    _check_settings("server", config.server)
    if getattr(config.server, "type", None) == "fedavg_he" and (
        "model_encrypt" not in getattr(config.clients, "outbound_processors", [])
        or "model_decrypt" not in getattr(config.clients, "inbound_processors", [])
    ):
        raise ValueError(
            'For fedavg_he, set clients.outbound_processors = ["model_encrypt"] '
            'and clients.inbound_processors = ["model_decrypt"].'
        )

    client_out, server_in = _direction("clients", "server")
    server_out, client_in = _direction("server", "clients")
    if user == "Server":
        section, outbound, inbound = config.server, server_out, server_in
    else:
        section, outbound, inbound = config.clients, client_out, client_in

    if hasattr(section, "quantization_level"):
        kwargs["quantization_level"] = section.quantization_level

    def build(names: list[str], direction: str) -> pipeline.Processor:
        processors = []
        for name in names:
            logging.info(
                "%s: Using Processor for %s payload: %s", user, direction, name
            )
            options = (processor_kwargs or {}).get(name, {})
            processors.append(
                registered_processors[name](name=name, **(kwargs | options))
            )
        return pipeline.Processor(processors)

    return build(outbound, "sending"), build(inbound, "receiving")
