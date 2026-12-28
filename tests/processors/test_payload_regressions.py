"""Payload fidelity and explicit failures at processor boundaries."""

import random
from struct import pack
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from plato.clients import simple
from plato.processors import (
    compress,
    decompress,
    model_dequantize,
    model_dequantize_int4,
    model_dequantize_qsgd,
    model_quantize,
    model_quantize_int4,
    model_quantize_qsgd,
    structured_pruning,
    unstructured_pruning,
)
from tests.integration.utils import build_minimal_config, configure_environment


def test_bfloat_quantization_preserves_integer_and_boolean_buffers():
    state = {"counter": torch.tensor(16777219), "mask": torch.tensor([True, False])}
    encoded = model_quantize.Processor(client_id=1).process(state)
    restored = model_dequantize.Processor(client_id=1).process(encoded)
    for key in state:
        assert encoded[key].dtype == state[key].dtype
        assert restored[key].dtype == state[key].dtype
        assert torch.equal(restored[key], state[key])


@pytest.mark.parametrize(
    "tensor", [torch.zeros(3), torch.empty(0, 2), torch.tensor(0.0)]
)
def test_qsgd_zero_and_empty_layers_roundtrip(tensor):
    encoded = model_quantize_qsgd.Processor(client_id=1).process({"w": tensor})
    restored = model_dequantize_qsgd.Processor(client_id=1).process(encoded)
    assert restored["w"].shape == tensor.shape
    assert torch.equal(restored["w"], tensor)


@pytest.mark.parametrize(
    "tensor", [torch.zeros(3), torch.empty(0, 2), torch.tensor(0.0), torch.randn(64)]
)
def test_int4_zero_empty_and_normal_layers_roundtrip(tensor):
    encoded = model_quantize_int4.Processor(client_id=1).process({"w": tensor})
    restored = model_dequantize_int4.Processor(client_id=1).process(encoded)
    assert restored["w"].shape == tensor.shape
    if tensor.numel() > 0 and torch.max(torch.abs(tensor)) > 1e-6:
        assert torch.mean((restored["w"] - tensor) ** 2).item() < 0.05
    else:
        assert torch.equal(restored["w"], tensor)


def test_int4_small_updates_retained():
    small_val = 1e-9
    tensor = torch.full((64,), small_val, dtype=torch.float32)
    encoded = model_quantize_int4.Processor(client_id=1).process({"w": tensor})
    restored = model_dequantize_int4.Processor(client_id=1).process(encoded)
    assert torch.allclose(restored["w"], tensor, atol=1e-12)


def test_int4_non_finite_rejected():
    nan_tensor = torch.tensor([float("nan"), 1.0], dtype=torch.float32)
    with pytest.raises(ValueError):
        model_quantize_int4.Processor(client_id=1).process({"w": nan_tensor})

    inf_tensor = torch.tensor([float("inf"), 1.0], dtype=torch.float32)
    with pytest.raises(ValueError):
        model_quantize_int4.Processor(client_id=1).process({"w": inf_tensor})


def test_qsgd_has_bounded_error_and_respects_random_seed():
    tensor = torch.tensor([[-3.2, -0.04, 0, 1.2], [2.0, -1.1, 0.75, 3.2]]).T
    encoder = model_quantize_qsgd.Processor(client_id=1, quantization_level=16)
    decoder = model_dequantize_qsgd.Processor(client_id=1, quantization_level=16)
    random.seed(17)
    first = encoder.process({"w": tensor})
    random.seed(17)
    second = encoder.process({"w": tensor})
    assert first == second
    restored = decoder.process(first)["w"]
    assert restored.shape == tensor.shape
    assert torch.max(torch.abs(restored - tensor)) <= 3.2 / 15 + 1e-6


@pytest.mark.parametrize("level", [2, 16, 64, 128])
@pytest.mark.parametrize("scale", [3.75, 1e38, 3e38])
def test_qsgd_finite_endpoints_and_error_bound_at_large_scales(level, scale):
    tensor = torch.tensor([scale, -scale, 0, 0.2 * scale], dtype=torch.float32)
    encoder = model_quantize_qsgd.Processor(client_id=1, quantization_level=level)
    decoder = model_dequantize_qsgd.Processor(client_id=1, quantization_level=level)
    random.seed(17)
    restored = decoder.process(encoder.process({"w": tensor}))["w"]
    assert restored.dtype == torch.float32
    assert torch.isfinite(restored).all()
    # Endpoints have no rounding uncertainty. Compare in float64 so the
    # independent error calculation cannot overflow at these valid scales.
    torch.testing.assert_close(
        restored[:3].double(), tensor[:3].double(), atol=0, rtol=1e-7
    )
    scale64 = tensor.abs().max().double()
    tolerance = scale64 * torch.finfo(torch.float32).eps * 2
    assert (restored.double() - tensor.double()).abs().max() <= (
        scale64 / (level - 1) + tolerance
    )


@pytest.mark.parametrize("level", [0, 1, 129])
def test_qsgd_invalid_levels_fail_explicitly(level):
    with pytest.raises(ValueError, match="level"):
        model_quantize_qsgd.Processor(quantization_level=level)
    with pytest.raises(ValueError, match="level"):
        model_dequantize_qsgd.Processor(quantization_level=level)


@pytest.mark.parametrize(
    "blob",
    [
        b"",
        pack("!fIh", 1, 1000000, 1) + pack("!h", 1),
        pack("!fIh", 1, 1, 0) + b"\x01trailing",
    ],
)
def test_qsgd_malformed_bytes_fail_explicitly(blob):
    with pytest.raises(ValueError):
        model_dequantize_qsgd.Processor(client_id=1).process({"w": blob})


def test_numpy_feature_compression_preserves_empty_target_dtype():
    features = np.arange(12, dtype=np.float32).reshape(3, 4)
    data = [(features, np.empty((0,), dtype=np.int64))]
    result = decompress.Processor().process(compress.Processor().process(data))
    np.testing.assert_array_equal(result[0][0], features)
    assert result[0][1].shape == (0,)
    assert result[0][1].dtype == np.int64


def test_numpy_compression_empty_batch_and_strided_array():
    encoder, decoder = compress.Processor(), decompress.Processor()
    assert decoder.process(encoder.process([])) == []
    array = np.arange(12, dtype=np.int16).reshape(3, 4).T
    np.testing.assert_array_equal(decoder.process(encoder.process(array)), array)


def test_heterogeneous_feature_batches_are_rejected_before_compression():
    data = [(np.ones((2, 3)), np.ones(2)), (np.ones((1, 3)), np.ones(1))]
    with pytest.raises(ValueError, match="shape|dtype"):
        compress.Processor().process(data)


@pytest.mark.parametrize(
    "name", ["model_randomized_response", "feature_additive_noise"]
)
def test_client_rejects_retired_privacy_processor_at_configuration(name):
    config = build_minimal_config()
    config["clients"]["outbound_processors"] = [name]
    with configure_environment(config):
        client = simple.Client()
        with pytest.raises(KeyError, match=name):
            client.configure()


@pytest.mark.parametrize("processor", [structured_pruning, unstructured_pruning])
def test_pruning_respects_the_payload_boundary(processor):
    body, head = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    model = torch.nn.Sequential(body, head)
    private = head.weight.detach().clone()
    prune = processor.Processor(
        trainer=SimpleNamespace(model=model), client_id=1, amount=1.0
    )
    payload = {"0.weight": body.weight.detach().clone(), "adapter": torch.ones(2)}
    result = prune.process(payload)
    assert result.keys() == payload.keys()
    assert torch.count_nonzero(result["0.weight"]) == 0
    torch.testing.assert_close(result["adapter"], payload["adapter"])
    torch.testing.assert_close(head.weight, private)
    assert prune.process({"adapter": payload["adapter"]}).keys() == {"adapter"}


@pytest.mark.parametrize("processor", [structured_pruning, unstructured_pruning])
def test_pruning_finds_a_shared_tensor_under_the_name_it_is_sent(processor):
    embedding, body = torch.nn.Embedding(4, 4), torch.nn.Linear(4, 4)
    output = torch.nn.Linear(4, 4, bias=False)
    output.weight = embedding.weight
    prune = processor.Processor(
        trainer=SimpleNamespace(model=torch.nn.Sequential(embedding, body, output)),
        client_id=1,
        amount=1.0,
    )
    weight = embedding.weight.detach().clone()

    # A private shared tensor is in the payload under neither name.
    result = prune.process({"1.weight": body.weight.detach().clone()})
    assert result.keys() == {"1.weight"}
    assert torch.equal(embedding.weight, weight)

    result = prune.process({"0.weight": weight})
    assert result.keys() == {"0.weight"}
    assert torch.count_nonzero(result["0.weight"]) == 0


def test_pruning_uses_replaced_trainer_model():
    trainer = SimpleNamespace(model=torch.nn.Linear(4, 2, bias=False))
    processor = unstructured_pruning.Processor(trainer=trainer, client_id=1, amount=0.5)
    processor.process(trainer.model.state_dict())
    trainer.model = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        trainer.model.weight.copy_(torch.arange(1, 9).reshape(2, 4))
    result = processor.process(trainer.model.state_dict())
    expected = torch.tensor([[0.0, 0, 0, 0], [5.0, 6, 7, 8]])
    assert torch.equal(result["weight"], expected)
