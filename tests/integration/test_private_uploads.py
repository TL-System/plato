"""Inspect the bytes that shipped personalized clients put on the socket."""

import asyncio
import importlib
import pickle
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from torch.utils.data import TensorDataset

from plato.algorithms import fedavg_personalized
from plato.clients import fedavg_personalized as personalized_client
from plato.config import TomlConfigLoader
from plato.models import registry
from plato.serialization.safetensor import deserialize_tree, serialize_tree
from plato.trainers.composable import ComposableTrainer
from tests.integration.utils import build_minimal_config, configure_environment

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/personalized_fl"
BODY = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4"}


class Images:
    """Four random CIFAR-sized images."""

    def __init__(self):
        self.data = TensorDataset(torch.randn(4, 3, 32, 32), torch.arange(4))

    def num_train_examples(self):
        return len(self.data)

    def get_train_set(self):
        return self.data


@pytest.mark.parametrize(
    ("method", "private_layers"),
    [
        ("fedper", {"linear"}),
        ("fedrep", {"linear"}),
        ("fedbabu", {"linear"}),
        ("lgfedavg", BODY),
        # These two train a separate private model instead of private layers.
        ("ditto", set()),
        ("apfl", set()),
    ],
)
def test_client_never_sends_private_layers(
    method, private_layers, tmp_path, monkeypatch
):
    path = EXAMPLES / f"configs/{method}_CIFAR10_resnet18.toml"
    config = TomlConfigLoader(path).load()
    config["clients"].update(comm_simulation=False, do_test=False)
    config["data"].update(sampler="iid", partition_size=4)
    del config["data"]["testset_sampler"]
    config["trainer"].update(epochs=2)
    if method == "ditto":
        # The first penalty is zero. A third private forward lets batch
        # normalization observe the effect of the second step's penalty.
        config["algorithm"]["personalization_epochs"] = 3
    del config["trainer"]["max_concurrency"]
    monkeypatch.syspath_prepend(str(EXAMPLES / method))
    trainer = importlib.import_module(f"{method}_trainer").Trainer

    async def participate(client, current_round, weights):
        """Train through the client's own handlers; return its state and events."""
        core, uploads = client._composable, [AsyncMock(), AsyncMock()]
        sio = SimpleNamespace(sid="session", emit=uploads[0])
        client.sio = sio
        await core.on_payload_to_arrive(
            {"id": 1, "current_round": current_round, "session_id": "test"}
        )
        await core.handle_server_payload(serialize_tree(weights))
        # An asynchronous server can also ask for a snapshot of the model.
        sio.emit = uploads[1]
        client.trainer.obtain_model_at_time = lambda *_: client.trainer.model
        await core.on_request_update({"client_id": 1, "time": 0})
        events = [[call.args for call in emit.await_args_list] for emit in uploads]
        update = client.trainer.model_update_strategy
        personal = getattr(update, "personalized_model", None)
        return (personal or client.trainer.model).state_dict(), events

    with configure_environment(config, runtime_root=tmp_path):
        torch.manual_seed(17)
        baseline = registry.get().state_dict()
        private = {k for k in baseline if private_layers & set(k.split("."))}
        client = personalized_client.Client(trainer=trainer, datasource=Images)
        for current_round in (1, config["trainer"]["rounds"] + 1):
            state, uploads = asyncio.run(participate(client, current_round, baseline))
            assert isinstance(client.trainer, ComposableTrainer)
            shared = client.trainer.require_model().state_dict()
            trained = [
                state[key].numpy().tobytes()
                for key in private or baseline
                if state[key].numel() > 1 and not state[key].equal(baseline[key])
            ]
            # FedBABU trains its head only in the final round.
            assert trained or (method, current_round) == ("fedbabu", 1)
            for events in uploads:
                raw = b"".join(data["data"] for name, data in events if name == "chunk")
                payload = deserialize_tree(pickle.loads(raw))
                assert payload.keys() == baseline.keys() - private
                for key, tensor in payload.items():
                    torch.testing.assert_close(tensor, shared[key], rtol=0, atol=0)
                sent = b"".join(pickle.dumps(event) for event in events) + raw
                assert not any(value in sent for value in trained)


class TiedModel(torch.nn.Module):
    """Public and private layers that use the same embedding tensor."""

    def __init__(self):
        super().__init__()
        embedding, output = torch.nn.Embedding(4, 3), torch.nn.Linear(3, 4)
        output.weight = embedding.weight
        self.encoder = torch.nn.Sequential(embedding, torch.nn.Linear(3, 3))
        self.decoder = torch.nn.Sequential(torch.nn.Linear(3, 3), output)


@pytest.mark.parametrize("private_layer", ["encoder", "decoder"])
def test_private_tensor_stays_private_under_every_name(private_layer, tmp_path):
    config = build_minimal_config(model_name="tied", rounds=2)
    config["algorithm"].update(
        type="fedavg_personalized", local_layer_names=[private_layer]
    )
    with configure_environment(config, runtime_root=tmp_path):
        model = TiedModel()
        trainer = ComposableTrainer(model=model)
        trainer.set_client_id(1)
        algorithm = fedavg_personalized.Algorithm(trainer)
        algorithm.set_client_id(1)
        payload = algorithm.extract_weights()
        public = ({"encoder", "decoder"} - {private_layer}).pop()
        assert payload and all(name.startswith(public) for name in payload)
        tensor = model.get_parameter("encoder.0.weight")
        shared = tensor.detach().clone()
        assert shared.numpy().tobytes() not in serialize_tree(payload)

        # The private tensor also survives the next server model.
        data = TensorDataset(torch.ones(1))
        trainer.current_round = 1
        trainer.train(data, [])
        algorithm.save_local_layers()
        algorithm.load_weights({k: v + 1 for k, v in model.state_dict().items()})
        trainer.current_round = 2
        trainer.train(data, [])
        assert torch.equal(tensor, shared)


def language_model(*, tied):
    model = torch.nn.ModuleDict(
        {
            "wte": torch.nn.Embedding(4, 3),
            "body": torch.nn.Linear(3, 3),
            "lm_head": torch.nn.Linear(3, 4, bias=False),
        }
    )
    if tied:
        model["lm_head"].weight = model["wte"].weight
    return model


@pytest.fixture
def tied_model():
    torch.manual_seed(17)
    return torch.nn.Sequential(OrderedDict(language_model(tied=True).named_children()))


@pytest.mark.parametrize("method", ["fedrep", "lgfedavg", "fedbabu"])
def test_tied_head_trains_only_in_the_local_phase(
    temp_config, monkeypatch, method, tied_model
):
    monkeypatch.syspath_prepend(str(EXAMPLES / method))
    trainer_cls = importlib.import_module(f"{method}_trainer").Trainer
    temp_config.algorithm.update(
        local_layer_names=["lm_head"], global_layer_names=["body"], local_epochs=1
    )
    phases = []

    def record_phase(module, _inputs):
        phases.append(
            (module.wte.weight.requires_grad, module.body.weight.requires_grad)
        )

    tied_model.register_forward_pre_hook(record_phase)
    trainer = trainer_cls(model=tied_model)
    data = TensorDataset(torch.tensor([0, 1]), torch.tensor([2, 3]))
    trainer.current_round = 1
    config = dict(temp_config.trainer, epochs=2 if method == "fedrep" else 1)
    trainer.train_model(config, data, [0, 1])
    if method == "fedbabu":
        trainer.current_round = 2
        trainer.train_model(config, data, [0, 1])
        assert phases == [(False, True), (True, False)]
    else:
        assert phases == [(True, False), (False, True)]
    assert tied_model.wte.weight is tied_model.lm_head.weight
    assert all(parameter.requires_grad for parameter in tied_model.parameters())


@pytest.mark.parametrize("name", ["wte", "lm_head"])
def test_fedbabu_preserves_a_frozen_head(temp_config, monkeypatch, name, tied_model):
    monkeypatch.syspath_prepend(str(EXAMPLES / "fedbabu"))
    temp_config.algorithm.update(local_layer_names=[name], global_layer_names=["body"])
    tied_model.wte.weight.requires_grad_(False)
    trainer = importlib.import_module("fedbabu_trainer").Trainer(model=tied_model)
    trainer.current_round = 1
    data = TensorDataset(torch.tensor([0, 1]), torch.tensor([2, 3]))
    trainer.train_model(dict(temp_config.trainer), data, [0, 1])
    assert not tied_model.lm_head.weight.requires_grad


def test_fedper_freezes_the_tied_shared_head(temp_config, monkeypatch, tied_model):
    monkeypatch.syspath_prepend(str(EXAMPLES / "fedper"))
    temp_config.algorithm.update(
        local_layer_names=["body"], global_layer_names=["lm_head"]
    )
    before = tied_model.wte.weight.detach().clone()
    trainer = importlib.import_module("fedper_trainer").Trainer(model=tied_model)
    trainer.current_round = 2
    data = TensorDataset(torch.tensor([0, 1]), torch.tensor([2, 3]))
    trainer.train_model(dict(temp_config.trainer), data, [0, 1])
    assert torch.equal(tied_model.lm_head.weight, before)


@pytest.mark.parametrize("private", ["wte", "lm_head"])
def test_either_name_of_a_tied_parameter_can_be_private(temp_config, private):
    temp_config.algorithm.local_layer_names = [private]
    trainer = ComposableTrainer(model=language_model(tied=True))
    algorithm = fedavg_personalized.Algorithm(trainer)
    algorithm.set_client_id(1)
    assert set(algorithm.extract_weights()) == {"body.weight", "body.bias"}


@pytest.mark.parametrize(
    ("private", "shared"), [("wte", "lm_head"), ("lm_head", "wte")]
)
def test_tied_parameter_cannot_be_both_private_and_shared(temp_config, private, shared):
    temp_config.algorithm.update(
        local_layer_names=[private], global_layer_names=[shared]
    )
    trainer = ComposableTrainer(model=language_model(tied=True))
    with pytest.raises(ValueError, match=r"wte\.weight.*lm_head\.weight"):
        fedavg_personalized.Algorithm(trainer)


def test_private_aliases_follow_snapshots_and_replacements(temp_config):
    temp_config.algorithm.local_layer_names = ["lm_head"]
    trainer = ComposableTrainer(model=language_model(tied=False))
    trainer.set_client_id(1)
    algorithm = fedavg_personalized.Algorithm(trainer)
    algorithm.set_client_id(1)
    tied = language_model(tied=True)
    shared = {"body.weight", "body.bias"}
    assert set(algorithm.extract_weights(tied)) == shared
    assert set(algorithm.extract_weights()) == shared | {"wte.weight"}

    trainer.model = tied
    algorithm.save_local_layers(filename="local.safetensors")
    path = Path(temp_config.params["model_path"]) / "local.safetensors"
    saved = deserialize_tree(path.read_bytes())
    assert set(saved) == {"wte.weight", "lm_head.weight"}
    assert set(algorithm.extract_weights()) == shared
    trainer.current_round = 1
    trainer.train(TensorDataset(torch.ones(1)), [])
    algorithm.load_weights({"wte.weight": saved["wte.weight"] + 1})
    trainer.current_round = 2
    trainer.train(TensorDataset(torch.ones(1)), [])
    torch.testing.assert_close(tied["wte"].weight, saved["wte.weight"])
