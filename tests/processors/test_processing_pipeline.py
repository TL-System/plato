"""Unit tests for processor pipelines and pruning utilities."""

from collections import OrderedDict
from types import SimpleNamespace
from typing import cast

import torch

from plato.processors import (
    model_compress,
    model_decompress,
    model_deepcopy,
    model_quantize,
    pipeline,
    safetensor_decode,
    safetensor_encode,
    structured_pruning,
    unstructured_pruning,
)
from plato.utils.zstd_helpers import get_zstd


def test_replacing_steps_around_the_codec_keeps_other_processors():
    """A callback can reuse a pipeline for another client and phase."""
    extra = model_deepcopy.Processor(name="metadata", client_id=1)
    replacement = model_deepcopy.Processor(name="metadata", client_id=2)
    first = model_deepcopy.Processor(name="first")
    encode = safetensor_encode.Processor(name="safetensor_encode")
    decode = safetensor_decode.Processor(name="safetensor_decode")
    compress = model_compress.Processor(name="model_compress")
    decompress = model_decompress.Processor(name="model_decompress")
    send = pipeline.Processor([first, encode, compress])
    receive = pipeline.Processor([decompress, decode, first])
    for pipe in (send, receive):
        pipe.set_at_codec(extra)
        pipe.set_at_codec(replacement)
    assert send.processors == [first, replacement, encode, compress]
    assert receive.processors == [decompress, decode, replacement, first]
    receive.set_at_codec(remove=("metadata",))
    assert receive.processors == [decompress, decode, first]


def test_quantize_then_compress_pipeline_roundtrip():
    """Quantization should run before compression inside a processor pipeline."""
    torch.manual_seed(0)
    state = OrderedDict(
        {"weight": torch.randn(2, 2, dtype=torch.float32), "bias": torch.ones(2)}
    )

    quant = model_quantize.Processor(name="quantize", client_id=1)
    compress = model_compress.Processor(
        name="compress", client_id=1, compression_level=3
    )
    encode = safetensor_encode.Processor()
    pipe = pipeline.Processor([quant, encode, compress])

    compressed = pipe.process(state)
    assert get_zstd().decompress(compressed) == encode.process(quant.process(state))
    decompressor = model_decompress.Processor(name="decompress", client_id=1)
    receive = pipeline.Processor([decompressor, safetensor_decode.Processor()])
    roundtrip = receive.process(compressed)

    assert roundtrip["weight"].dtype == torch.bfloat16
    assert torch.allclose(
        roundtrip["weight"].to(torch.float32), state["weight"], atol=1e-2
    )
    assert torch.equal(roundtrip["bias"], state["bias"])


def test_structured_pruning_zeroes_all_channels():
    """Structured pruning with amount=1 should prune every structured channel."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    trainer = SimpleNamespace(model=model)
    layer = cast(torch.nn.Linear, model[0])
    bias = layer.bias
    assert bias is not None
    original_bias = bias.detach().cpu().clone()

    processor = structured_pruning.Processor(
        name="structured",
        trainer=trainer,
        amount=1.0,
        dim=0,
        pruning_method="ln",
        norm=2,
        client_id=1,
    )

    pruned_state = processor.process(model.state_dict())
    weight = pruned_state["0.weight"]
    assert torch.equal(weight, torch.zeros_like(weight))
    assert torch.equal(pruned_state["0.bias"], original_bias)


def test_unstructured_pruning_removes_fraction_of_weights():
    """Global unstructured pruning should set the lowest-magnitude weights to zero."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    trainer = SimpleNamespace(model=model)

    processor = unstructured_pruning.Processor(
        name="unstructured",
        trainer=trainer,
        amount=0.5,
        client_id=1,
    )

    pruned_state = processor.process(model.state_dict())
    weight = pruned_state["0.weight"]
    zero_fraction = (weight == 0).sum().item() / weight.numel()
    assert zero_fraction >= 0.5
