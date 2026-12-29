"""Key ownership and evaluation for the shipped HE servers."""

import asyncio
import importlib
import logging
import runpy
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from plato.config import Config
from plato.utils import homo_enc

ROOT = Path(__file__).resolve().parents[2]
MASKCRYPT = ROOT / "examples/secure_aggregation/maskcrypt"


@pytest.fixture(autouse=True)
def isolated_runtime(temp_config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    "config",
    [
        ROOT / "configs/MNIST/fedavg_lenet5_he.toml",
        MASKCRYPT / "maskcrypt_MNIST_lenet5.toml",
        MASKCRYPT / "maskcrypt_CIFAR10_resnet18.toml",
    ],
)
def test_shipped_he_runs_evaluate_on_clients(config):
    settings = tomllib.loads(config.read_text())
    assert settings["clients"]["do_test"] is True
    assert settings["server"]["do_test"] is False
    if config.parent == MASKCRYPT:
        assert settings["trainer"]["rounds"] % 2 == 0


def test_maskcrypt_rejects_an_incomplete_pair(monkeypatch):
    monkeypatch.syspath_prepend(str(MASKCRYPT))
    module = importlib.import_module("maskcrypt_server")
    homo_enc.create_ckks_contexts()
    Config().server.do_test = False
    Config().clients.do_test = True
    Config().trainer.rounds = 3
    with pytest.raises(ValueError, match=r"trainer\.rounds.*even"):
        module.Server(model=lambda: torch.nn.Linear(2, 1)).configure()


@pytest.mark.parametrize("name", ["plato.servers.fedavg_he", "maskcrypt_server"])
def test_encrypted_runs_refuse_to_resume(monkeypatch, name):
    monkeypatch.syspath_prepend(str(MASKCRYPT))
    module = importlib.import_module(name)
    Config().args.resume = True
    with pytest.raises(SystemExit, match="without --resume"):
        module.Server(model=lambda: torch.nn.Linear(2, 1))


def test_missing_public_context_does_not_create_keys():
    from plato.servers.fedavg_he import Server

    with pytest.raises(FileNotFoundError, match="public"):
        Server()
    assert not Path(".ckks_context").exists()


def test_key_setup_keeps_an_existing_context():
    existing = Path(".ckks_context/context")
    existing.parent.mkdir()
    existing.write_bytes(b"key")
    with pytest.raises(SystemExit, match=r"Remove .*\.ckks_context"):
        runpy.run_path(homo_enc.__file__, run_name="__main__")
    assert existing.read_bytes() == b"key"
    assert list(existing.parent.iterdir()) == [existing]


def test_missing_client_key_does_not_create_a_different_key():
    from plato.processors import model_decrypt

    trainer = SimpleNamespace(model=torch.nn.Linear(2, 1))
    with pytest.raises(FileNotFoundError, match="client"):
        model_decrypt.Processor(client_id=1, trainer=trainer)
    assert not Path(".ckks_context").exists()


def test_server_cannot_enable_client_decryption():
    from plato.processors import model_decrypt

    trainer = SimpleNamespace(model=torch.nn.Linear(2, 1))
    with pytest.raises(ValueError, match="client"):
        model_decrypt.Processor(server_id=0, trainer=trainer)


def test_public_context_alone_starts_server_and_cannot_decrypt():
    from plato.processors import model_decrypt
    from plato.servers.fedavg_he import Server

    homo_enc.create_ckks_contexts()
    client_file = Path(".ckks_context/client")
    assert client_file.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        homo_enc.create_ckks_contexts()
    client_file.unlink()
    assert not Server().he_context.has_secret_key()
    trainer = SimpleNamespace(model=torch.nn.Linear(2, 1))
    with pytest.raises(FileNotFoundError, match="client"):
        model_decrypt.Processor(client_id=1, trainer=trainer)
    assert not client_file.exists()


def test_server_rejects_private_context_in_public_location():
    from plato.servers.fedavg_he import Server

    homo_enc.create_ckks_contexts()
    Path(".ckks_context/client").replace(".ckks_context/public")
    with pytest.raises(ValueError, match="key type"):
        Server()


@pytest.mark.parametrize("server_test,client_test", [(True, True), (False, False)])
def test_he_rejects_invalid_test_location(server_test, client_test):
    from plato.servers.fedavg_he import Server

    homo_enc.create_ckks_contexts()
    Config().server.do_test = server_test
    Config().clients.do_test = client_test
    with pytest.raises(ValueError, match=r"server.do_test.*clients.do_test"):
        Server().configure()


@pytest.mark.parametrize("selective", [False, True])
def test_he_reports_client_mean_and_sends_aggregate_to_next_round(
    monkeypatch, selective, caplog
):
    from plato.processors import model_decrypt
    from plato.servers import fedavg_he

    homo_enc.create_ckks_contexts()
    Config().server.do_test = False
    Config().clients.do_test = True
    module = fedavg_he
    if selective:
        monkeypatch.syspath_prepend(str(MASKCRYPT))
        module = importlib.import_module("maskcrypt_server")
        Config().trainer.rounds = 2
    Config().trainer.target_accuracy = 0.6
    server = module.Server(model=lambda: torch.nn.Linear(2, 1, bias=False))
    server.configure()
    warnings = [
        record.message
        for record in caplog.records
        if record.levelno == logging.WARNING and "cannot be resumed" in record.message
    ]
    assert len(warnings) == 1
    assert "checkpoints" in warnings[0] and "final model" in warnings[0]
    assert "initial weights" in warnings[0]
    assert not server.he_context.has_secret_key()
    monkeypatch.setattr(server.trainer, "test", lambda *_: pytest.fail("server test"))
    client = model_decrypt.Processor(client_id=1, trainer=server.trainer)
    baseline = server.trainer.model.weight.detach().clone()
    server.current_round = 1
    server.updates = [
        SimpleNamespace(
            client_id=i,
            report=SimpleNamespace(
                num_samples=n,
                accuracy=accuracy,
                training_time=1,
                comm_time=0,
                processing_time=0,
            ),
            payload=torch.tensor([0]),
        )
        for i, n, accuracy in [(1, 1, 0.1), (2, 3, 0.9)]
    ]
    mask = None
    if selective:
        asyncio.run(server._process_reports())
        assert server._reached_target(server.accuracy) is None
        server.current_round += 1
        mask = server.customize_server_payload(None)
        assert mask == [0]
    for update, values in zip(server.updates, [[1.0, 2.0], [3.0, 4.0]], strict=True):
        update.payload = homo_enc.encrypt_weights(
            {"weight": torch.tensor([values])}, context=client.context, indices=mask
        )
    asyncio.run(server._process_reports())
    assert server.accuracy == pytest.approx(0.7)
    assert server._reached_target(server.accuracy) == "target_accuracy"
    torch.testing.assert_close(server.trainer.model.weight, baseline)
    server.current_round += 1
    received = client.process(server.customize_server_payload(None))
    torch.testing.assert_close(
        received["weight"].float(), torch.tensor([[2.5, 3.5]]), atol=2e-5, rtol=0
    )
