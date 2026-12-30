"""Payload fidelity and explicit failures at processor boundaries."""

import random
from copy import deepcopy
from struct import pack
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.utils import prune

from plato.clients import simple
from plato.processors import (
    compress,
    decompress,
    model_dequantize,
    model_dequantize_qsgd,
    model_quantize,
    model_quantize_qsgd,
    registry,
    structured_pruning,
    unstructured_pruning,
)
from plato.serialization.safetensor import deserialize_tree
from plato.servers import fedavg
from tests.integration.utils import build_minimal_config, configure_environment


def test_bfloat_quantization_preserves_integer_and_boolean_buffers():
    state = {"counter": torch.tensor(16777219), "mask": torch.tensor([True, False])}
    encoded = model_quantize.Processor(client_id=1).process(state)
    restored = model_dequantize.Processor(client_id=1).process(encoded)
    for key in state:
        assert encoded[key].dtype == state[key].dtype
        assert restored[key].dtype == state[key].dtype
        assert torch.equal(restored[key], state[key])


def qsgd_roundtrip(state, **kwargs):
    encoded = model_quantize_qsgd.Processor(client_id=1, **kwargs).process(state)
    return encoded, model_dequantize_qsgd.Processor(client_id=1).process(encoded)


@pytest.mark.parametrize("level", [8, 64])
@pytest.mark.parametrize("shape", [(3, 1), (0, 2), (1, 1, 1)])
def test_qsgd_zero_and_empty_layers_roundtrip(level, shape):
    tensor = torch.zeros(shape)
    encoded, restored = qsgd_roundtrip({"w": tensor}, quantization_level=level)
    assert isinstance(encoded["w"], bytes)
    assert restored["w"].shape == tensor.shape
    assert torch.equal(restored["w"], tensor)


@pytest.mark.parametrize("level", [2, 8, 9, 64, 128])
def test_qsgd_is_right_on_average_within_one_step(level):
    tensor = torch.tensor([[-3.2, -0.04, 0, 1.2], [2.0, -1.1, 0.75, 3.2]]).T
    step, draws = 3.2 / (level - 1), 4000
    random.seed(17)
    _, restored = qsgd_roundtrip(
        {str(i): tensor for i in range(draws)}, quantization_level=level
    )
    errors = torch.stack([value - tensor for value in restored.values()])
    assert errors.abs().max() <= step * (1 + 1e-5)
    # A draw's standard deviation is at most half a step: allow five of the mean's.
    assert errors.mean(0).abs().max() <= 5 * step / 2 / draws**0.5


def test_qsgd_draws_from_python_and_not_from_torch():
    state = {"a": torch.randn(20, 30), "b": torch.randn(5, 5)}
    before = torch.get_rng_state()
    encoded = []
    for seed in (17, 17, 18):
        # The server builds its processors before it applies `random_seed`.
        encoder = model_quantize_qsgd.Processor(client_id=1)
        random.seed(seed)
        encoded.append(encoder.process(state))
    assert encoded[0] == encoded[1] != encoded[2]
    assert torch.equal(torch.get_rng_state(), before)


def test_qsgd_patterns_do_not_repeat_when_client_selection_resets_random():
    state = {"w": torch.randn(20, 30)}
    encoder = model_quantize_qsgd.Processor(server_id=1)
    random.seed(17)
    first = encoder.process(state)
    random.seed(17)
    assert encoder.process(state) != first


@pytest.mark.parametrize("level", [2, 8, 16, 64, 128])
@pytest.mark.parametrize("scale", [3.75, 1e38, 3e38])
def test_qsgd_finite_endpoints_and_error_bound_at_large_scales(level, scale):
    tensor = torch.tensor([[scale, -scale, 0, 0.2 * scale]], dtype=torch.float32)
    random.seed(17)
    restored = qsgd_roundtrip({"w": tensor}, quantization_level=level)[1]["w"]
    assert restored.dtype == torch.float32
    assert torch.isfinite(restored).all()
    # Endpoints have no rounding uncertainty. Compare in float64 so the
    # independent error calculation cannot overflow at these valid scales.
    torch.testing.assert_close(
        restored[0, :3].double(), tensor[0, :3].double(), atol=0, rtol=1e-7
    )
    scale64 = tensor.abs().max().double()
    tolerance = scale64 * torch.finfo(torch.float32).eps * 2
    assert (restored.double() - tensor.double()).abs().max() <= (
        scale64 / (level - 1) + tolerance
    )


@pytest.mark.parametrize("shape", [(3, 5), (4, 2), (50257, 2)])
@pytest.mark.parametrize("level, values_per_byte", [(8, 2), (9, 1)])
def test_qsgd_packs_two_values_per_byte_up_to_eight_levels(
    shape, level, values_per_byte
):
    tensor = torch.linspace(-1, 1, shape[0] * shape[1]).reshape(shape)
    encoded, restored = qsgd_roundtrip({"w": tensor}, quantization_level=level)
    header = 6 + 4 * len(shape)
    assert len(encoded["w"]) == header + -(-tensor.numel() // values_per_byte)
    assert restored["w"].shape == shape
    assert (restored["w"] - tensor).abs().max() <= (1 + 1e-5) / (level - 1)


def test_qsgd_leaves_small_and_integer_tensors_alone():
    state = {
        "running_var": torch.tensor([1e-6, 5.0]),
        "scalar": torch.tensor(0.3),
        "counter": torch.tensor(16777219),
        "table": torch.tensor([[1, 2], [3, 4]]),
    }
    encoded, restored = qsgd_roundtrip(state, quantization_level=8)
    for name, tensor in state.items():
        for result in (encoded[name], restored[name]):
            assert result.dtype == tensor.dtype
            assert torch.equal(result, tensor)


def test_qsgd_refuses_values_that_are_not_finite():
    with pytest.raises(ValueError, match="finite"):
        qsgd_roundtrip({"w": torch.tensor([[1.0, float("nan")]])})


@pytest.mark.parametrize(
    "sender, receiver", [("clients", "server"), ("server", "clients")]
)
def test_qsgd_level_is_configured_only_where_the_payload_is_sent(sender, receiver):
    users = {
        "clients": ("Client", {"client_id": 1}),
        "server": ("Server", {"server_id": 1}),
    }
    config = build_minimal_config()
    config[sender]["outbound_processors"] = ["model_quantize_qsgd"]
    config[sender]["quantization_level"] = 8
    config[receiver]["inbound_processors"] = ["model_dequantize_qsgd"]
    tensor = torch.linspace(-1, 1, 30).reshape(5, 6)
    with configure_environment(config):
        user, ids = users[sender]
        encoded = registry.get(user, **ids)[0].process({"w": tensor})
        user, ids = users[receiver]
        restored = registry.get(user, **ids)[1].process(encoded)["w"]
    assert len(deserialize_tree(encoded)["w"]) == 14 + 15
    codes = restored * 7
    torch.testing.assert_close(codes, codes.round())
    assert (restored - tensor).abs().max() <= (1 + 1e-5) / 7


@pytest.mark.parametrize("section", ["clients", "server"])
@pytest.mark.parametrize("level", [1, 129, 8.0])
def test_server_refuses_an_invalid_qsgd_level_before_it_starts_clients(section, level):
    config = build_minimal_config()
    config["server"]["do_test"] = False
    config[section]["quantization_level"] = level
    with configure_environment(config):
        with pytest.raises(ValueError, match="quantization_level .* 2 to 128"):
            fedavg.Server().configure()


@pytest.mark.parametrize("level", [0, 1, 129, 8.0])
def test_qsgd_invalid_levels_fail_explicitly(level):
    with pytest.raises(ValueError, match="level"):
        model_quantize_qsgd.Processor(quantization_level=level)


@pytest.mark.parametrize("level", [8, 64])
def test_qsgd_cut_or_extended_messages_fail_explicitly(level):
    encoded, _ = qsgd_roundtrip({"w": torch.ones(3, 3)}, quantization_level=level)
    decoder = model_dequantize_qsgd.Processor(client_id=1)
    blob = encoded["w"]
    for bad in [blob[:size] for size in range(len(blob))] + [blob + b"\x01"]:
        with pytest.raises(ValueError, match="QSGD"):
            decoder.process({"w": bad})


@pytest.mark.parametrize(
    "blob",
    [
        pack("!fBBI", 1, 64, 1, 4294967295) + b"\x01",
        pack("!fBBI", 1, 1, 1, 1) + b"\x01",
        pack("!fBBI", 1, 129, 1, 1) + b"\x01",
        pack("!fBBI", float("nan"), 64, 1, 1) + b"\x01",
        pack("!fBBI", -1, 64, 1, 1) + b"\x01",
        pack("!fBBI", 1, 64, 1, 1) + b"\x40",
        pack("!fBBI", 1, 64, 1, 1) + b"\x80",
        pack("!fBBI", 1, 8, 1, 2) + b"\x18",
        pack("!fBBI", 1, 4, 1, 2) + b"\x14",
    ],
)
def test_qsgd_malformed_bytes_fail_explicitly(blob):
    with pytest.raises(ValueError, match="QSGD"):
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


@pytest.mark.parametrize("section", ["clients", "server"])
@pytest.mark.parametrize("setting", ["outbound_processors", "inbound_processors"])
def test_server_refuses_processors_written_as_text(section, setting):
    config = build_minimal_config()
    config["server"]["do_test"] = False
    config[section][setting] = "model_quantize"
    message = rf"{section}\.{setting} must be a list, .*, not 'model_quantize'"
    with configure_environment(config):
        with pytest.raises(ValueError, match=message):
            fedavg.Server().configure()


def test_client_rejects_unknown_processor_at_configuration():
    config = build_minimal_config()
    config["clients"]["outbound_processors"] = ["missing"]
    with configure_environment(config):
        client = simple.Client()
        with pytest.raises(ValueError, match="No such processor: missing"):
            client.configure()


@pytest.mark.parametrize(
    "sender, receiver", [("Client", "Server"), ("Server", "Client")]
)
@pytest.mark.parametrize(
    "name",
    ["model_deepcopy", "model_quantize", "structured_pruning", "unstructured_pruning"],
)
def test_default_receiver_reads_an_implicitly_encoded_payload(name, sender, receiver):
    config = build_minimal_config()
    section = "clients" if sender == "Client" else "server"
    config[section]["outbound_processors"] = [name]
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3), torch.nn.Linear(4, 4))
    trainer = SimpleNamespace(model=model)
    ids = {"Client": {"client_id": 1}, "Server": {"server_id": 1}}
    with configure_environment(config):
        outbound, _ = registry.get(sender, trainer=trainer, **ids[sender])
        _, inbound = registry.get(receiver, trainer=trainer, **ids[receiver])
        sent = outbound.process(model.state_dict())
        received = inbound.process(sent)
    packed = deserialize_tree(sent)
    assert received.keys() == model.state_dict().keys()
    for key, value in received.items():
        assert torch.equal(value, packed[key])
        assert value.dtype == model.state_dict()[key].dtype


@pytest.mark.parametrize("processor", [structured_pruning, unstructured_pruning])
@pytest.mark.parametrize("ids", [{"client_id": 1}, {"server_id": 2}])
def test_pruning_warns_only_if_no_layer_matches(processor, ids, caplog):
    model = torch.nn.Sequential(torch.nn.Embedding(4, 4), torch.nn.Linear(4, 4))
    prune = processor.Processor(trainer=SimpleNamespace(model=model), **ids)

    def warnings(payload):
        caplog.clear()
        with caplog.at_level("INFO"):
            prune.process(payload)
        assert len(caplog.records) == 1
        return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]

    assert warnings(model.state_dict()) == []
    (warning,) = warnings({"0.weight": torch.ones(4, 4)})
    assert "Pruning changed nothing" in warning
    assert warning.startswith("[Client #1]" if "client_id" in ids else "[Server #2]")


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


@pytest.mark.parametrize(
    "method", ["ln", "random", prune.L1Unstructured, prune.RandomUnstructured]
)
@pytest.mark.parametrize("delta", [False, True])
def test_pruning_matches_torch_on_the_supplied_weights(method, delta):
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3), torch.nn.Linear(4, 2))
    original = deepcopy(model.state_dict())
    payload = {k: v.flip(0) * 0.01 for k, v in original.items()} if delta else original
    reference = deepcopy(model)
    reference.load_state_dict(payload)
    trainer = SimpleNamespace(model=model)
    torch.manual_seed(42)
    if isinstance(method, str):
        processor = structured_pruning.Processor(
            trainer=trainer,
            client_id=1,
            amount=0.5,
            dim=0,
            norm=2,
            pruning_method=method,
        )
        for layer in reference:
            if method == "ln":
                prune.ln_structured(layer, "weight", amount=0.5, n=2, dim=0)
            else:
                prune.random_structured(layer, "weight", amount=0.5, dim=0)
    else:
        processor = unstructured_pruning.Processor(
            trainer=trainer, client_id=1, amount=0.5, pruning_method=method
        )
        prune.global_unstructured(
            [(layer, "weight") for layer in reference],
            pruning_method=method,
            amount=0.5,
        )
    for layer in reference:
        prune.remove(layer, "weight")

    torch.manual_seed(42)
    sent = deepcopy(payload)
    result = processor.process(sent)
    torch.testing.assert_close(result, reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(sent, payload, rtol=0, atol=0)
    torch.testing.assert_close(model.state_dict(), original, rtol=0, atol=0)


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
