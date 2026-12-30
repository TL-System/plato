"""The sender chooses how to transfer a payload in either direction."""

import asyncio
import random
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

from plato.clients import simple
from plato.processors import model, registry
from plato.serialization.safetensor import serialize_tree
from plato.servers import fedavg
from tests.integration.utils import build_minimal_config, configure_environment
from tests.test_utils.fakes import FakeDatasource, FakeModel

STOCK = {
    "base": None,
    "model_deepcopy": None,
    "structured_pruning": None,
    "unstructured_pruning": None,
    "model_quantize": "model_dequantize",
    "model_quantize_qsgd": "model_dequantize_qsgd",
    "safetensor_encode": "safetensor_decode",
    "model_compress": "model_decompress",
}
INVALID_PAIRS = {
    ("model_quantize_qsgd", "model_quantize"),
    ("model_quantize_qsgd", "structured_pruning"),
    ("model_quantize_qsgd", "unstructured_pruning"),
}


@pytest.mark.parametrize(
    "sender,receiver", [("Client", "Server"), ("Server", "Client")]
)
@pytest.mark.parametrize(
    "steps", [(), *permutations(STOCK, 1), *permutations(STOCK, 2)], ids="-".join
)
def test_stock_steps_match_explicit_pipelines_bit_for_bit(
    temp_config, sender, receiver, steps
):
    torch.manual_seed(23)
    net = torch.nn.Linear(7, 5)
    net.register_buffer("count", torch.tensor(16777219))
    trainer = SimpleNamespace(model=net)
    ids = {"Client": {"client_id": 1}, "Server": {"server_id": 0}}
    section = temp_config.clients if sender == "Client" else temp_config.server
    section.outbound_processors = list(steps)
    section.quantization_level = 7
    if steps in INVALID_PAIRS:
        # The first step produces bytes, so the second would fail after training.
        with pytest.raises(
            ValueError, match=rf"put {steps[1]} before model_quantize_qsgd"
        ):
            registry.get("Server")
        return
    send, _ = registry.get(sender, trainer=trainer, **ids[sender])
    _, receive = registry.get(receiver, trainer=trainer, **ids[receiver])

    # Build the fully spelled-out pipelines directly, without registry.get.
    outbound = [s for s in steps if s not in ("safetensor_encode", "model_compress")]
    outbound.append("safetensor_encode")
    if "model_compress" in steps:
        outbound.append("model_compress")
    inbound = [inverse for name in reversed(outbound) if (inverse := STOCK[name])]
    expected = net.state_dict()
    random.seed(17)
    for user, names in [(sender, outbound), (receiver, inbound)]:
        for name in names:
            processor = registry.registered_processors[name](
                trainer=trainer, quantization_level=7, **ids[user]
            )
            expected = processor.process(expected)

    random.seed(17)
    wire = send.process(net.state_dict())
    assert isinstance(wire, bytes)
    actual = receive.process(wire)
    assert [p.name for p in receive.processors] == inbound
    assert actual.keys() == expected.keys()
    for key, tensor in actual.items():
        assert (tensor.dtype, tensor.shape) == (
            expected[key].dtype,
            expected[key].shape,
        )
        assert tensor.numpy().tobytes() == expected[key].numpy().tobytes()


@pytest.mark.parametrize(
    "steps", [["model_compress"], ["model_compress", "safetensor_encode"]]
)
def test_client_compression_alone_is_enough(steps):
    config = build_minimal_config()
    config["clients"]["outbound_processors"] = steps
    with configure_environment(config):
        send, _ = registry.get("Client", client_id=1)
        _, receive = registry.get("Server", server_id=0)
        weights = {"w": torch.arange(5)}
        assert torch.equal(receive.process(send.process(weights))["w"], weights["w"])
        assert [p.name for p in send.processors] == [
            "safetensor_encode",
            "model_compress",
        ]


def test_compression_handles_mixed_features_and_empty_targets(temp_config):
    temp_config.clients.outbound_processors = ["model_compress"]
    send, _ = registry.get("Client", client_id=1)
    _, receive = registry.get("Server", server_id=0)
    batches = [
        (torch.arange(12).reshape(3, 4).T, torch.tensor([1, 0, 1, 0])),
        (np.arange(6, dtype=np.float32).reshape(2, 3).T, np.empty(0, dtype=np.int64)),
    ]
    restored = receive.process(send.process(batches))
    torch.testing.assert_close(restored[0], batches[0])
    for got, wanted in zip(restored[1], batches[1], strict=True):
        np.testing.assert_array_equal(got, wanted, strict=True)


@pytest.mark.parametrize(
    "outbound, inbound",
    [
        (["model_quantize"], []),
        (["model_quantize"], ["safetensor_decode"]),
        (["model_compress"], ["safetensor_decode"]),
        ([], ["model_decompress"]),
        (["model_compress"], ["safetensor_decode", "model_decompress"]),
        (
            ["model_quantize", "model_compress"],
            ["model_dequantize", "model_decompress"],
        ),
    ],
)
@pytest.mark.parametrize(
    "sender,receiver", [("clients", "server"), ("server", "clients")]
)
def test_mismatched_receiver_stops_server_at_setup(sender, receiver, outbound, inbound):
    config = build_minimal_config()
    config["server"]["do_test"] = False
    config[sender]["outbound_processors"] = outbound
    config[receiver]["inbound_processors"] = inbound
    with configure_environment(config):
        with pytest.raises(
            ValueError, match=rf"remove .*{receiver}\.inbound_processors"
        ):
            fedavg.Server().configure()


def test_he_without_upload_encryption_cannot_send_even_from_a_separate_client(
    monkeypatch, tmp_path
):
    from plato.utils import homo_enc

    monkeypatch.chdir(tmp_path)
    homo_enc.create_ckks_contexts()
    config = build_minimal_config()
    config["server"].update(type="fedavg_he", do_test=False)
    config["clients"].update(
        inbound_processors=["model_decrypt"], do_test=True, comm_simulation=False
    )
    with configure_environment(config):
        client = simple.Client(model=FakeModel, datasource=FakeDatasource)
        send = AsyncMock()
        monkeypatch.setattr(
            client.communication_strategy, "send_report_and_payload", send
        )
        initial = homo_enc.encrypt_weights(
            FakeModel().state_dict(), context=homo_enc.get_ckks_context(), indices=[]
        )

        async def run_assignment():
            core = client._require_composable()
            await core.on_payload_to_arrive(
                {"id": 1, "current_round": 1, "session_id": "test"}
            )
            await core.handle_server_payload(serialize_tree(initial))

        with pytest.raises(
            ValueError, match=r"clients\.outbound_processors.*model_encrypt"
        ):
            try:
                asyncio.run(run_assignment())
            finally:
                send.assert_not_awaited()


@pytest.mark.parametrize("missing", ["model_encrypt", "model_decrypt"])
def test_full_he_needs_explicit_client_steps_before_launch(
    missing, tmp_path, monkeypatch
):
    from plato.servers import fedavg_he
    from plato.utils import homo_enc

    monkeypatch.chdir(tmp_path)
    homo_enc.create_ckks_contexts()
    config = build_minimal_config()
    config["server"].update(type="fedavg_he", do_test=False)
    config["clients"].update(
        do_test=True,
        outbound_processors=["model_encrypt"],
        inbound_processors=["model_decrypt"],
    )
    del config["clients"][
        "outbound_processors" if missing == "model_encrypt" else "inbound_processors"
    ]
    with configure_environment(config):
        server = fedavg_he.Server(model=FakeModel)
        monkeypatch.setattr(
            server, "_start_clients", lambda: pytest.fail("launched a client")
        )
        with pytest.raises(ValueError, match=missing):
            server.run(simple.Client(model=FakeModel, datasource=FakeDatasource))


@pytest.mark.parametrize(
    "quantize,undo",
    [
        ("model_quantize", "model_dequantize"),
        ("model_quantize_qsgd", "model_dequantize_qsgd"),
    ],
)
@pytest.mark.parametrize("position", ["before", "after", "server"])
def test_he_cannot_quantize_an_encrypted_payload(temp_config, quantize, undo, position):
    temp_config.server.type = "fedavg_he"
    clients = temp_config.clients
    clients.outbound_processors = ["model_encrypt"]
    clients.inbound_processors = ["model_decrypt"]
    if position == "server":
        temp_config.server.outbound_processors = [quantize]
        clients.inbound_processors.insert(0, undo)
    elif position == "before":
        clients.outbound_processors.insert(0, quantize)
    else:
        clients.outbound_processors.append(quantize)
    with pytest.raises(ValueError, match=rf"fedavg_he.*remove {quantize}"):
        registry.get("Server")


def test_compressed_he_keeps_the_server_out_of_decryption(
    temp_config, tmp_path, monkeypatch
):
    from plato.utils import homo_enc

    monkeypatch.chdir(tmp_path)
    homo_enc.create_ckks_contexts()
    temp_config.server.type = "fedavg_he"
    temp_config.server.outbound_processors = ["model_compress"]
    temp_config.clients.outbound_processors = ["model_encrypt", "model_compress"]
    temp_config.clients.inbound_processors = ["model_decompress", "model_decrypt"]
    trainer = SimpleNamespace(model=torch.nn.Linear(3, 1, bias=False))
    upload, download = registry.get("Client", client_id=1, trainer=trainer)
    broadcast, collect = registry.get("Server", server_id=0)
    state = trainer.model.state_dict()
    encrypted = collect.process(upload.process(state))
    assert encrypted["indices"] == [0, 1, 2]
    assert encrypted["unencrypted_weights"].size == 0
    assert isinstance(encrypted["encrypted_weights"], bytes)
    restored = download.process(broadcast.process(encrypted))
    torch.testing.assert_close(
        restored["weight"].float(), state["weight"], atol=2e-5, rtol=0
    )


def test_maskcrypt_switches_phases_on_a_reused_compressed_pipeline(
    temp_config, tmp_path, monkeypatch
):
    from plato.utils import homo_enc

    example = (
        Path(__file__).resolve().parents[2] / "examples/secure_aggregation/maskcrypt"
    )
    monkeypatch.syspath_prepend(str(example))
    from maskcrypt_callbacks import MaskCryptCallback

    monkeypatch.chdir(tmp_path)
    homo_enc.create_ckks_contexts()
    temp_config.params["session_id"] = "test"
    temp_config.server.outbound_processors = ["model_compress"]
    temp_config.clients.outbound_processors = ["model_compress"]
    trainer = SimpleNamespace(model=torch.nn.Linear(3, 1, bias=False))
    client = SimpleNamespace(client_id=1, trainer=trainer, state={"maskcrypt": {}})
    callback = MaskCryptCallback()
    upload, download = registry.get("Client", client_id=1, trainer=trainer)
    broadcast, collect = registry.get("Server", server_id=0)
    weights = trainer.model.state_dict()
    aggregate = homo_enc.encrypt_weights(
        weights, context=homo_enc.get_ckks_context(), indices=[]
    )
    for i in range(1, 5):
        client.current_round = i
        proposal = [(i - 1) // 2]
        client.state["maskcrypt"]["final_mask"] = proposal
        callback.on_inbound_received(client, download)
        callback.on_outbound_ready(client, None, upload)
        if i % 2:
            received = download.process(broadcast.process(aggregate))
            torch.testing.assert_close(received["weight"].float(), weights["weight"])
            assert collect.process(upload.process(proposal)) == proposal
        else:
            assert download.process(broadcast.process(proposal)) == proposal
            aggregate = collect.process(upload.process(weights))
            assert aggregate["indices"] == proposal
            assert aggregate["unencrypted_weights"].size == 2


def test_explicit_lists_keep_the_senders_independent_levels(temp_config):
    for side, level in [(temp_config.clients, 7), (temp_config.server, 32)]:
        side.outbound_processors = ["model_quantize_qsgd", "model_compress"]
        side.inbound_processors = ["model_decompress", "model_dequantize_qsgd"]
        side.quantization_level = level
    upload, download = registry.get("Client", client_id=1)
    broadcast, collect = registry.get("Server", server_id=0)
    weights = {"w": torch.linspace(-1, 1, 35).reshape(5, 7)}
    for send, receive, scale in [(upload, collect, 6), (broadcast, download, 31)]:
        restored = receive.process(send.process(weights))["w"] * scale
        torch.testing.assert_close(restored, restored.round())
    assert temp_config.clients.outbound_processors == [
        "model_quantize_qsgd",
        "model_compress",
    ]
    assert temp_config.server.inbound_processors == [
        "model_decompress",
        "model_dequantize_qsgd",
    ]


def test_qsgd_refuses_a_different_level_on_the_receiver(temp_config):
    temp_config.clients.outbound_processors = ["model_quantize_qsgd"]
    temp_config.clients.quantization_level = 7
    temp_config.server.inbound_processors = ["model_dequantize_qsgd"]
    temp_config.server.quantization_level = 8
    with pytest.raises(ValueError, match=r"remove .*server\.quantization_level"):
        registry.get("Server")


def test_custom_sender_needs_an_explicit_receiver_even_if_it_does_nothing(
    temp_config, monkeypatch
):
    class Rounding(model.Processor):
        def _process_layer(self, layer):
            return layer.round()

    monkeypatch.setitem(registry.registered_processors, "rounding", Rounding)
    temp_config.clients.outbound_processors = ["rounding"]
    with pytest.raises(
        ValueError, match=r"rounding.*server\.inbound_processors = \[\]"
    ):
        registry.get("Server")
    temp_config.server.inbound_processors = []
    send, _ = registry.get("Client", client_id=1)
    _, receive = registry.get("Server", server_id=0)
    state = {"w": torch.tensor([1.1, 2.6])}
    assert torch.equal(receive.process(send.process(state))["w"], state["w"].round())


def test_custom_steps_cannot_hide_a_missing_stock_inverse(temp_config, monkeypatch):
    class Negate(model.Processor):
        def _process_layer(self, layer):
            return -layer

    monkeypatch.setitem(registry.registered_processors, "negate", Negate)
    temp_config.server.outbound_processors = ["negate", "model_compress"]
    temp_config.clients.inbound_processors = ["negate"]
    with pytest.raises(
        ValueError, match=r"clients\.inbound_processors.*model_decompress"
    ):
        registry.get("Server")
    temp_config.clients.inbound_processors = ["model_decompress", "negate"]
    send, _ = registry.get("Server", server_id=0)
    _, receive = registry.get("Client", client_id=1)
    state = {"w": torch.tensor([-1.1, 2.6])}
    assert torch.equal(receive.process(send.process(state))["w"], state["w"])


@pytest.mark.parametrize(
    "setting,name",
    [("outbound_processors", "compress"), ("inbound_processors", "decompress")],
)
def test_array_only_settings_point_to_model_compression(temp_config, setting, name):
    setattr(temp_config.clients, setting, [name])
    with pytest.raises(ValueError, match="model_compress"):
        registry.get("Server")


@pytest.mark.parametrize("name", ["missing", 7, ["model_compress"]])
def test_server_checks_client_processor_names_before_training(temp_config, name):
    temp_config.clients.outbound_processors = [name]
    with pytest.raises(ValueError, match="No such processor"):
        registry.get("Server")


def test_client_cannot_decrypt_before_decoding(temp_config):
    temp_config.server.type = "fedavg_he"
    temp_config.clients.outbound_processors = ["model_encrypt"]
    temp_config.clients.inbound_processors = ["model_decrypt", "safetensor_decode"]
    with pytest.raises(
        ValueError, match=r"clients\.inbound_processors.*safetensor_decode"
    ):
        registry.get("Server")


@pytest.mark.parametrize(
    "steps", [["model_decompress"], ["model_dequantize"], ["safetensor_decode"]]
)
def test_inverse_steps_are_not_senders(temp_config, steps):
    temp_config.clients.outbound_processors = steps
    with pytest.raises(ValueError, match=r"clients\.outbound_processors"):
        registry.get("Server")
