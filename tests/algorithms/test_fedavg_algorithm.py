"""Tests for FedAvg payload filtering and dtype-safe weight handling."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from plato.algorithms.fedavg import Algorithm as FedAvgAlgorithm


class AdapterToyModel(torch.nn.Module):
    """Toy model with a custom adapter."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Linear(4, 4)
        self.adapter = torch.nn.Linear(4, 4, bias=False)
        self.register_buffer("token_count", torch.tensor([7], dtype=torch.int64))


class AdapterAlgorithm(FedAvgAlgorithm):
    """An application can choose its own tensors."""

    def _weight_names(self, model, state_dict):
        return ["adapter.weight"]


class DtypeToyModel(torch.nn.Module):
    """Toy model with mixed dtypes for casting safeguards."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones((2, 2), dtype=torch.float32))
        self.register_buffer("step", torch.tensor([1], dtype=torch.int64))
        self.register_buffer("flag", torch.tensor([True, False], dtype=torch.bool))


class BFloat16ToyModel(torch.nn.Module):
    """Toy model for bf16 transport-cast regression coverage."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.ones((2, 2), dtype=torch.bfloat16)
        )


class TiedToyModel(torch.nn.Module):
    """Toy language model that uses one tensor as embedding and output layer."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = torch.nn.Embedding(4, 3)
        self.body = torch.nn.Linear(3, 3)
        self.decoder = torch.nn.Linear(3, 4, bias=False)
        self.decoder.weight = self.encoder.weight


def _algorithm_for(
    model: torch.nn.Module, algorithm: type[FedAvgAlgorithm] = FedAvgAlgorithm
) -> FedAvgAlgorithm:
    trainer = cast(Any, SimpleNamespace(model=model))
    return algorithm(trainer=trainer)


def _clone_state_dict(model: torch.nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (name, tensor.detach().clone()) for name, tensor in model.state_dict().items()
    )


def test_algorithm_cannot_keep_its_own_model():
    algorithm = _algorithm_for(torch.nn.Linear(2, 1))
    with pytest.raises(AttributeError, match="model.*no setter"):
        setattr(algorithm, "model", torch.nn.Linear(2, 1))


def test_load_and_extract_follow_the_training_context(temp_config):
    from plato.trainers.composable import ComposableTrainer

    original = torch.nn.Linear(2, 1)
    before = _clone_state_dict(original)
    trainer = ComposableTrainer(model=original)
    algorithm = FedAvgAlgorithm(trainer)
    replacement = torch.nn.Linear(2, 1)
    trainer.context.model = replacement
    assert trainer.model is algorithm.model is replacement

    snapshot = torch.nn.Linear(2, 1)
    weights = algorithm.extract_weights(snapshot)
    torch.testing.assert_close(weights, snapshot.state_dict())
    algorithm.load_weights(weights)
    torch.testing.assert_close(replacement.state_dict(), weights)
    torch.testing.assert_close(original.state_dict(), before)
    assert algorithm.model is replacement


def test_snapshot_supplies_its_own_weights_and_size_limit():
    algorithm = FedAvgAlgorithm(trainer=None)
    snapshot = torch.nn.Linear(2, 1)
    torch.testing.assert_close(
        algorithm.extract_weights(snapshot), snapshot.state_dict()
    )
    setattr(snapshot, "plato_max_payload_size_mb", 0.000001)
    with pytest.raises(ValueError, match="payload size"):
        algorithm.extract_weights(snapshot)
    assert algorithm.model is None


def test_mlx_snapshot_and_live_model_without_native_arrays():
    from plato.algorithms import mlx_fedavg
    from plato.trainers.mlx import ComposableMLXTrainer, MLXTrainingContext

    trainer = object.__new__(ComposableMLXTrainer)
    trainer.context = MLXTrainingContext()
    trainer.model = SimpleNamespace(parameters=lambda: {"w": torch.tensor([1])})
    algorithm = mlx_fedavg.Algorithm(trainer)
    snapshot = trainer.model
    trainer.model = SimpleNamespace(parameters=lambda: {"w": torch.tensor([2])})
    assert algorithm.extract_weights(snapshot)["w"].item() == 1
    assert algorithm.extract_weights()["w"].item() == 2
    assert trainer.context.model is trainer.model is algorithm.model


def test_adapter_payload_extract_load_round_trip():
    """A custom selector exchanges only the adapter and loads it safely."""
    torch.manual_seed(1)
    source_model = AdapterToyModel()
    source_algorithm = _algorithm_for(source_model, AdapterAlgorithm)

    payload = source_algorithm.extract_weights()
    assert list(payload.keys()) == ["adapter.weight"]

    torch.manual_seed(2)
    target_model = AdapterToyModel()
    before = _clone_state_dict(target_model)

    target_algorithm = _algorithm_for(target_model, AdapterAlgorithm)
    target_algorithm.load_weights(payload)

    after = target_model.state_dict()
    assert torch.equal(after["adapter.weight"], payload["adapter.weight"])
    assert torch.equal(after["backbone.weight"], before["backbone.weight"])
    assert torch.equal(after["backbone.bias"], before["backbone.bias"])
    assert torch.equal(after["token_count"], before["token_count"])

    round_trip_payload = target_algorithm.extract_weights()
    assert list(round_trip_payload.keys()) == ["adapter.weight"]
    assert torch.equal(round_trip_payload["adapter.weight"], payload["adapter.weight"])


def test_load_weights_casts_dtype_and_rounds_non_float_tensors():
    """Incoming partial payloads should be cast to model dtypes."""
    model = DtypeToyModel()
    algorithm = _algorithm_for(model)

    inbound = OrderedDict(
        {
            "weight": torch.full((2, 2), 2.5, dtype=torch.float64),
            "step": torch.tensor([3.6], dtype=torch.float32),
            "flag": torch.tensor([0.2, 0.8], dtype=torch.float32),
        }
    )

    algorithm.load_weights(inbound)

    state = model.state_dict()
    assert state["weight"].dtype == torch.float32
    assert torch.allclose(state["weight"], torch.full_like(state["weight"], 2.5))
    assert state["step"].dtype == torch.int64
    assert int(state["step"].item()) == 4
    assert state["flag"].dtype == torch.bool
    assert torch.equal(state["flag"], torch.tensor([False, True]))


def test_extract_weights_casts_bfloat16_payloads_for_transport():
    """bf16 tensors should be cast to fp32 for safe payload serialization."""
    model = BFloat16ToyModel()
    algorithm = _algorithm_for(model)

    payload = algorithm.extract_weights()
    assert payload["weight"].dtype == torch.float32

    inbound = OrderedDict(
        {"weight": torch.full((2, 2), 3.5, dtype=torch.float32)}
    )
    algorithm.load_weights(inbound)

    state = model.state_dict()
    assert state["weight"].dtype == torch.bfloat16
    assert torch.allclose(
        state["weight"].float(),
        torch.full((2, 2), 3.5, dtype=torch.float32),
    )


def test_extract_weights_respects_optional_payload_size_limit():
    """Payload extraction should fail fast if a configured max size is exceeded."""
    model = torch.nn.Linear(32, 32, bias=False)
    setattr(model, "plato_max_payload_size_mb", 0.0001)
    algorithm = _algorithm_for(model)

    with pytest.raises(ValueError, match="payload size"):
        algorithm.extract_weights()


def test_fedavg_full_mode_round_trip_with_large_weights():
    """Full-state FedAvg flow should remain compatible for non-adapter models."""
    torch.manual_seed(3)
    model = torch.nn.Linear(1024, 1024, bias=False)
    algorithm = _algorithm_for(model)

    baseline = algorithm.extract_weights()
    assert list(baseline.keys()) == ["weight"]

    received = [OrderedDict((name, tensor + 0.25) for name, tensor in baseline.items())]
    deltas = algorithm.compute_weight_deltas(baseline, received)
    updated = algorithm.update_weights(deltas[0])

    algorithm.load_weights(updated)

    state = model.state_dict()
    assert torch.allclose(state["weight"], received[0]["weight"])


def test_tied_tensor_is_sent_once_and_loads_under_both_names():
    """A shared tensor travels under its first name and updates both layers."""
    sender = _algorithm_for(TiedToyModel())
    payload = sender.extract_weights()
    assert list(payload) == ["encoder.weight", "body.weight", "body.bias"]

    # Payloads and checkpoints from earlier versions also hold the second name.
    old_payload = {**payload, "decoder.weight": payload["encoder.weight"]}
    for weights in (payload, old_payload):
        model = TiedToyModel()
        _algorithm_for(model).load_weights(weights)
        state = model.state_dict()
        assert list(state) == [*payload, "decoder.weight"]
        for name, value in old_payload.items():
            assert torch.equal(state[name], value)
        assert model.decoder.weight is model.encoder.weight


def test_tied_tensor_is_averaged_once():
    """Deltas of a tied model apply to the shared tensor exactly once."""
    server = _algorithm_for(TiedToyModel())
    baseline = server.extract_weights()
    received = {name: value + 1 for name, value in baseline.items()}
    (delta,) = server.compute_weight_deltas(baseline, [received])
    server.load_weights(server.update_weights(delta))
    state = server.require_model().state_dict()
    expected = baseline["encoder.weight"] + delta["encoder.weight"]
    assert torch.equal(state["encoder.weight"], expected)
    assert torch.equal(state["decoder.weight"], state["encoder.weight"])


@pytest.mark.parametrize(
    "name,value",
    [
        ("plato_finetune_mode", "adapter"),
        ("plato_trainable_parameter_names", ("decoder.weight", "encoder.weight")),
    ],
)
def test_fedavg_refuses_old_adapter_markers(name, value):
    """Ignoring an old marker could disclose the entire backbone."""
    model = TiedToyModel()
    setattr(model, name, value)
    with pytest.raises(ValueError, match="_weight_names"):
        _algorithm_for(model).extract_weights()


def test_equal_but_separate_tensors_are_all_sent():
    """Only a shared tensor is left out, never an equal copy of one."""
    model = TiedToyModel()
    model.decoder.weight = torch.nn.Parameter(model.encoder.weight.detach().clone())
    assert list(_algorithm_for(model).extract_weights()) == list(model.state_dict())
