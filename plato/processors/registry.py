"""Build both ends of each payload transfer from the sender's processors."""

import json
import logging

from plato.config import Config
from plato.processors import (
    base,
    model_compress,
    model_decompress,
    model_deepcopy,
    model_dequantize,
    model_dequantize_qsgd,
    model_quantize,
    model_quantize_qsgd,
    pipeline,
    safetensor_decode,
    safetensor_encode,
    structured_pruning,
    unstructured_pruning,
)

registered_processors: dict[str, type[base.Processor]] = {
    "base": base.Processor,
    "model_deepcopy": model_deepcopy.Processor,
    "model_quantize": model_quantize.Processor,
    "model_dequantize": model_dequantize.Processor,
    "model_compress": model_compress.Processor,
    "model_quantize_qsgd": model_quantize_qsgd.Processor,
    "model_decompress": model_decompress.Processor,
    "model_dequantize_qsgd": model_dequantize_qsgd.Processor,
    "structured_pruning": structured_pruning.Processor,
    "unstructured_pruning": unstructured_pruning.Processor,
    "safetensor_encode": safetensor_encode.Processor,
    "safetensor_decode": safetensor_decode.Processor,
}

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


def register_he_processors() -> None:
    """Load TenSEAL only when explicitly requested."""
    from plato.processors import model_decrypt, model_encrypt

    registered_processors["model_encrypt"] = model_encrypt.Processor
    registered_processors["model_decrypt"] = model_decrypt.Processor


def _check_settings(name: str, section) -> None:
    """Check names on both sides without constructing the peer's processors."""
    if hasattr(section, "quantization_level"):
        model_quantize_qsgd.check_level(section.quantization_level)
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
            if not isinstance(step, str) or (
                step not in registered_processors and step not in _HE
            ):
                raise ValueError(f"No such processor: {step}")
            if step in _HE and _HE[step] != f"{name}.{setting}":
                raise ValueError(f"Use {step} only in {_HE[step]}.")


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
        # QSGD replaces weight tensors with packed bytes.
        for step in steps[steps.index("model_quantize_qsgd") + 1 :]:
            if step in ("model_quantize", "structured_pruning", "unstructured_pruning"):
                raise ValueError(
                    f"In {sender}.outbound_processors, put {step} before "
                    "model_quantize_qsgd."
                )
        # If both send QSGD they may choose their levels independently.
        level = getattr(source, "quantization_level", model_quantize_qsgd.DEFAULT_LEVEL)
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
        if "model_encrypt" in outbound or "model_decrypt" in inbound:
            register_he_processors()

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
