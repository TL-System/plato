"""
This registry for Processors contains framework-specific implementations of
Processors for data payloads.

Having a registry of all available classes is convenient for retrieving an instance
based on a configuration at run-time.
"""

import logging
from typing import Tuple

from plato.config import Config
from plato.processors import (
    base,
    compress,
    decompress,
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
    "compress": compress.Processor,
    "decompress": decompress.Processor,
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


def register_he_processors():
    """Register homomorphic encryption processors if needed."""
    if (
        "model_encrypt" in registered_processors
        and "model_decrypt" in registered_processors
    ):
        return

    try:
        from plato.processors import model_decrypt, model_encrypt
    except (ModuleNotFoundError, ImportError) as exc:
        logging.error(
            "Homomorphic encryption processors requested but unavailable: %s", exc
        )
        raise

    registered_processors.update(
        {
            "model_encrypt": model_encrypt.Processor,
            "model_decrypt": model_decrypt.Processor,
        }
    )


def get(
    user: str, processor_kwargs=None, **kwargs
) -> tuple[pipeline.Processor, pipeline.Processor]:
    """Get an instance of the processor."""
    outbound_processors = []
    inbound_processors = []

    assert user in ("Server", "Client")

    if user == "Server":
        config = Config().server
    else:
        config = Config().clients

    # Check both sections here: the server gets here before it starts any client.
    for name, section in (("server", Config().server), ("clients", Config().clients)):
        if hasattr(section, "quantization_level"):
            model_quantize_qsgd.check_level(section.quantization_level)
        for setting in ("outbound_processors", "inbound_processors"):
            value = getattr(section, setting, [])
            if not isinstance(value, list):
                raise ValueError(
                    f"{name}.{setting} must be a list, for example "
                    f'{setting} = ["name", "another_name"], not {value!r}.'
                )
    if hasattr(config, "quantization_level"):
        kwargs["quantization_level"] = config.quantization_level

    if hasattr(config, "outbound_processors"):
        outbound_processors = config.outbound_processors

    if hasattr(config, "inbound_processors"):
        inbound_processors = config.inbound_processors

    if not outbound_processors:
        outbound_processors = ["safetensor_encode"]
    elif (
        "model_encrypt" in outbound_processors
        and "safetensor_encode" not in outbound_processors
    ):
        outbound_processors = [*outbound_processors, "safetensor_encode"]

    if not inbound_processors:
        inbound_processors = ["safetensor_decode"]
    elif (
        "model_decrypt" in inbound_processors
        and "safetensor_decode" not in inbound_processors
    ):
        inbound_processors = ["safetensor_decode", *inbound_processors]

    for processor in outbound_processors:
        logging.info("%s: Using Processor for sending payload: %s", user, processor)
    for processor in inbound_processors:
        logging.info("%s: Using Processor for receiving payload: %s", user, processor)

    # Check if HE processors are needed based on server configuration
    server_type = getattr(Config().server, "type", None)
    he_requested = (
        "model_encrypt" in outbound_processors
        or "model_decrypt" in inbound_processors
        or server_type == "fedavg_he"
    )
    if he_requested:
        # FedAvg server with homomorphic encryption needs to import tenseal,
        # which is not available on all platforms such as macOS
        register_he_processors()
        logging.info("%s: Using homomorphic encryption processors.", user)

    def map_f(name):
        if name not in registered_processors:
            raise ValueError(f"No such processor: {name}")
        if processor_kwargs is not None and name in processor_kwargs:
            this_kwargs = {**kwargs, **(processor_kwargs[name])}
        else:
            this_kwargs = kwargs

        return registered_processors[name](name=name, **this_kwargs)

    outbound_processors = list(map(map_f, outbound_processors))
    inbound_processors = list(map(map_f, inbound_processors))

    return pipeline.Processor(outbound_processors), pipeline.Processor(
        inbound_processors
    )
