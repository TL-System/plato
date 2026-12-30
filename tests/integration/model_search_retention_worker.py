"""Main-guarded real-model probes; collection imports only the standard library."""

from __future__ import annotations

import copy
import importlib
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

REPOSITORY = Path(__file__).resolve().parents[2]


def emit(event: str, **fields: Any) -> None:
    """Persist observations before the server's process shutdown."""
    root = Path(os.environ["PLATO_RETENTION_ROOT"])
    data = {"event": event, "pid": os.getpid(), **fields}
    with (root / f"events-{os.getpid()}.jsonl").open("a") as stream:
        stream.write(json.dumps(data) + "\n")


def family_module() -> Any:
    family = os.environ["PLATO_RETENTION_FAMILY"]
    directory = (
        REPOSITORY / "examples" / "gradient_leakage_attacks"
        if family == "dlg"
        else REPOSITORY / "examples" / "model_search" / family
    )
    sys.path.insert(0, str(directory))
    return importlib.import_module("dlg_model" if family == "dlg" else family)


def clone(weights: Any) -> dict[str, Any]:
    return {key: value.detach().cpu().clone() for key, value in weights.items()}


def fixture(count: int, client_id: int = 0) -> Any:
    import torch
    from torch.utils.data import TensorDataset

    generator = torch.Generator().manual_seed(1234 + client_id)
    inputs = torch.randn(count, 3, 32, 32, generator=generator) * 0.2
    inputs += client_id * 0.1
    targets = (torch.arange(count) + client_id) % 10
    return TensorDataset(inputs, targets)


class TinyDatasource:
    """CIFAR-shaped data for the socket and checkpoint runs."""

    def __init__(self) -> None:
        from plato.config import Config

        client_id = Config().args.id or 0
        if Config().data.sampler == "iid":
            from torchvision.datasets import FakeData
            from torchvision.transforms import Compose, RandomCrop, ToTensor

            # Keep client inputs fixed and exercise random crops in the sBN pass.
            self.testset = FakeData(6, (3, 32, 32), transform=ToTensor())
            self.trainset = self.testset
            if not client_id:
                crop = Compose([RandomCrop(32, padding=4), ToTensor()])
                self.trainset = FakeData(6, (3, 32, 32), transform=crop)
        else:
            self.trainset = fixture(2 if client_id == 1 else 6, client_id)
            self.testset = self.trainset
        emit("local_data", client_id=client_id, samples=len(self.trainset))

    def get_train_set(self) -> Any:
        return self.trainset

    def get_test_set(self) -> Any:
        return self.testset

    def num_train_examples(self) -> int:
        return len(self.trainset)

    def num_test_examples(self) -> int:
        return len(self.testset)


class ClientObserver:
    """Observe actual payload replacement and learned weights without changing them."""

    def on_inbound_received(self, client: Any, inbound_processor: Any) -> None:
        pass

    def on_inbound_processed(self, client: Any, data: Any) -> None:
        model = client.trainer.model
        assert model is client.trainer.context.model is client.algorithm.model
        assert {
            key: list(value.shape) for key, value in model.state_dict().items()
        } == {key: list(value.shape) for key, value in data.items()}
        client._retention_baseline = clone(data)
        emit(
            "client_replaced_before_load",
            client_id=client.client_id,
            round=client.current_round,
            classifier_bias=data["linear.bias"].tolist(),
            first_conv_channels=model.conv1.out_channels,
        )

    def on_outbound_ready(
        self, client: Any, report: Any, outbound_processor: Any
    ) -> None:
        import torch

        weights = client.algorithm.extract_weights()
        changed = sum(
            not torch.equal(value, client._retention_baseline[key])
            for key, value in weights.items()
            if "weight" in key or "bias" in key
        )
        assert changed > 0
        assert all(torch.isfinite(value).all() for value in weights.values())
        emit(
            "client_trained",
            client_id=client.client_id,
            samples=report.num_samples,
            changed_parameters=changed,
            shapes={key: list(v.shape) for key, v in weights.items()},
        )


class LossObserver:
    """Record real local training losses through the existing callback API."""

    def on_train_run_start(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_train_run_end(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_train_epoch_start(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_train_epoch_end(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_train_step_start(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_train_step_end(
        self, trainer: Any, config: Any, batch: Any, loss: Any, **kwargs: Any
    ) -> None:
        scalar = float(loss)
        assert math.isfinite(scalar)
        emit("training_loss", client_id=trainer.client_id, loss=scalar)

    def on_test_outputs(self, trainer: Any, outputs: Any, **kwargs: Any) -> Any:
        return outputs


def aggregate_reference(baseline: Any, payloads: Any) -> dict[str, Any]:
    """Independently index every shared channel with the family's uniform average."""
    import torch

    result = clone(baseline)
    for key, value in baseline.items():
        if "weight" not in key and "bias" not in key:
            continue
        total = torch.zeros_like(value)
        count = torch.zeros_like(value)
        for payload in payloads:
            local = payload[key]
            region = tuple(slice(0, length) for length in local.shape)
            total[region] += local
            count[region] += 1
        result[key] = torch.where(count > 0, total / count.clamp_min(1), value)
    return result


def channel_reference(weights: Any, *, rolling: bool) -> dict[str, Any]:
    """Index the known ResNet18 modules independently of the algorithm's key loop."""
    import torch

    result = clone(weights)

    def permutation(key: str) -> Any:
        value = weights[key]
        if rolling:
            return (torch.arange(value.shape[0]) - 1) % value.shape[0]
        norms = torch.linalg.vector_norm(value, dim=(1, 2, 3))
        return torch.argsort(norms, descending=True)

    def normalize(prefix: str, order: Any) -> None:
        for suffix in ("weight", "bias"):
            result[prefix + suffix] = weights[prefix + suffix].index_select(0, order)

    order = permutation("conv1.weight")
    result["conv1.weight"] = weights["conv1.weight"].index_select(0, order)
    for layer in range(1, 5):
        for block in range(2):
            prefix = f"layer{layer}.{block}."
            incoming = order
            normalize(prefix + "batchnorm1.", incoming)
            first = permutation(prefix + "conv1.weight")
            result[prefix + "conv1.weight"] = (
                weights[prefix + "conv1.weight"]
                .index_select(1, incoming)
                .index_select(0, first)
            )
            normalize(prefix + "batchnorm2.", first)
            order = permutation(prefix + "conv2.weight")
            result[prefix + "conv2.weight"] = (
                weights[prefix + "conv2.weight"]
                .index_select(1, first)
                .index_select(0, order)
            )
            shortcut = prefix + "shortcut.weight"
            if shortcut in weights:
                result[shortcut] = weights[shortcut].index_select(1, incoming)
                result[shortcut] = result[shortcut].index_select(0, order)
    normalize("bn4.", order)
    result["linear.weight"] = weights["linear.weight"].index_select(1, order)
    return result


def compare(actual: Any, expected: Any, *, parameters_only: bool = False) -> float:
    import torch

    errors = []
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if parameters_only and "weight" not in key and "bias" not in key:
            continue
        torch.testing.assert_close(actual[key], value, rtol=1e-5, atol=1e-6, msg=key)
        errors.append(float((actual[key].float() - value.float()).abs().max()))
    return max(errors, default=0.0)


def train_batch(model: Any) -> float:
    import torch

    model.train()
    baseline = clone(model.state_dict())
    inputs, labels = fixture(2).tensors
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    outputs = model(inputs)
    assert torch.isfinite(outputs).all()
    loss = torch.nn.functional.cross_entropy(outputs, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
    optimizer.step()
    assert any(
        not torch.equal(value, baseline[key])
        for key, value in model.state_dict().items()
        if "weight" in key
    )
    return float(loss.detach())


class ServerObserver:
    """Assert numerical aggregation, alignment, running statistics and shutdown."""

    def on_training_will_start(self, server: Any, **kwargs: Any) -> None:
        server._retention_baseline = clone(server.algorithm.model.state_dict())
        emit(
            "server_trainer_initialized",
            channels=server.trainer.model.conv1.out_channels,
            model_rate_parameters=server.trainer.model.linear.in_features,
        )

    def on_clients_selected(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_clients_processed(self, *args: Any, **kwargs: Any) -> None:
        pass

    def on_weights_received(self, server: Any, weights_received: Any) -> None:
        counts = sorted(update.report.num_samples for update in server.updates)
        assert counts == [2, 6]
        server._retention_expected = aggregate_reference(
            server._retention_baseline, weights_received
        )
        emit("server_received", counts=counts, payloads=len(weights_received))

    def on_weights_aggregated(self, server: Any, updates: Any) -> None:
        import torch

        family = os.environ["PLATO_RETENTION_FAMILY"]
        expected = server._retention_presort
        if family != "heterofl":
            expected = channel_reference(expected, rolling=family == "fedrolex")
        error = compare(
            server.algorithm.model.state_dict(), expected, parameters_only=True
        )
        emit(
            "channel_alignment_oracle",
            max_error=error,
            parameter_tensors=sum("weight" in key or "bias" in key for key in expected),
            weighting="uniform average over clients containing each channel",
        )
        if family == "fedrolex":
            before = clone(server.algorithm.model.state_dict())
            expected_second = channel_reference(before, rolling=True)
            server.algorithm.sort_channels()
            second_error = compare(server.algorithm.model.state_dict(), expected_second)
            assert not torch.equal(
                before["conv1.weight"], expected_second["conv1.weight"]
            )
            emit(
                "second_rolling_alignment",
                max_error=second_error,
                first_conv_order=[63, *range(63)],
            )
        model = server.trainer.model
        if family == "heterofl":
            statistics = [
                module
                for module in model.modules()
                if isinstance(module, torch.nn.BatchNorm2d)
            ]
            assert statistics and all(
                int(m.num_batches_tracked) == 3 for m in statistics
            )
            assert all(torch.isfinite(m.running_mean).all() for m in statistics)
            assert any(torch.count_nonzero(m.running_mean) for m in statistics)
            emit(
                "sbn_statistics",
                batchnorm_modules=len(statistics),
                min_batches=min(int(m.num_batches_tracked) for m in statistics),
            )
        model.eval()
        with torch.no_grad():
            assert torch.isfinite(model(fixture(2).tensors[0])).all()
        loss = train_batch(copy.deepcopy(model))
        emit("post_alignment_backward", loss=loss)
        server._retention_verified = True

    def on_server_will_close(self, server: Any, **kwargs: Any) -> None:
        assert server._retention_verified and server.current_round == 1
        emit("success", round=server.current_round, real_socket=True)


def observe_client_run(*args: Any) -> None:
    from plato.client import run
    from plato.config import Config

    run(*args)
    emit("child_returned", client_id=Config().args.id)


def configured_trainer(module: Any) -> None:
    from torch import nn

    from plato.callbacks.trainer import LogProgressCallback
    from plato.config import Config

    def build(model_rate=0.5, track=False, configs=None):
        return nn.BatchNorm2d(int(8 * model_rate), track_running_stats=track)

    trainer = module.ServerTrainer(model=build, callbacks=[LossObserver])
    params = Config().parameters.model
    assert trainer.model.num_features == int(8 * getattr(params, "model_rate", 0.5))
    assert trainer.model.track_running_stats == params.track
    assert [type(c) for c in trainer.callback_handler] == [
        LogProgressCallback,
        LossObserver,
    ]
    algorithm = module.Algorithm(trainer)
    algorithm.model_class = build
    algorithm.current_config = ([2] * 4, [1.0] * 4)
    snapshot = copy.deepcopy(trainer.model)
    snapshot.weight.detach().fill_(7)
    assert (algorithm.extract_weights(snapshot)["weight"] == 7).all()
    assert (algorithm.extract_weights()["weight"] == 1).all()
    assert algorithm.model is trainer.model is trainer.context.model
    emit("success")


def socket_round(module: Any) -> None:
    import multiprocessing as mp

    import psutil

    from plato.clients import simple
    from plato.servers import base

    family = os.environ["PLATO_RETENTION_FAMILY"]
    model = module.resnet.resnet18 if family == "heterofl" else module.resnet18
    server = module.Server(
        model=model,
        algorithm=module.Algorithm,
        trainer=module.ServerTrainer,
        datasource=TinyDatasource,
    )
    client = simple.Client(
        model=model,
        datasource=TinyDatasource,
        callbacks=[ClientObserver],
        trainer_callbacks=[LossObserver],
        lifecycle_strategy=module.ClientLifecycle(),
    )
    if os.environ["PLATO_RETENTION_CASE"] == "checkpoint":
        server.run(client=client)
        emit("success", round=server.current_round)
        return
    server.callback_handler.add_callback(ServerObserver)
    original_response = server.customize_server_response
    original_aggregated = server.weights_aggregated

    def inspect_aggregate(updates: Any) -> None:
        actual = clone(server.require_algorithm().model.state_dict())
        error = compare(actual, server._retention_expected, parameters_only=True)
        server._retention_presort = actual
        emit(
            "aggregation_oracle",
            max_error=error,
            weighting="uniform channel average",
            parameter_tensors=sum("weight" in key or "bias" in key for key in actual),
        )
        if family == "anycostfl":
            import torch

            ties = []
            for key, value in actual.items():
                if value.ndim != 4 or "shortcut" in key:
                    continue
                independent = server._retention_expected[key]
                exact_norms = torch.linalg.vector_norm(value, dim=(1, 2, 3))
                independent_norms = torch.linalg.vector_norm(independent, dim=(1, 2, 3))
                if not torch.equal(
                    torch.argsort(exact_norms, descending=True),
                    torch.argsort(independent_norms, descending=True),
                ):
                    ordered = exact_norms.sort().values
                    ties.append(
                        {
                            "tensor": key,
                            "max_weight_error": float(
                                (value - independent).abs().max()
                            ),
                            "max_norm_error": float(
                                (exact_norms - independent_norms).abs().max()
                            ),
                            "min_adjacent_norm_gap": float(
                                (ordered[1:] - ordered[:-1]).min()
                            ),
                        }
                    )
            emit("aggregation_rounding_and_norm_ties", reordered_near_ties=ties)
        original_aggregated(updates)

    server.weights_aggregated = inspect_aggregate
    selection_index = 0

    def select(response: dict[str, Any], client_id: int) -> dict[str, Any]:
        nonlocal selection_index
        # Check both overlapping channels and channels absent from the whole round.
        target = (0.25, 0.5)[selection_index]
        selection_index += 1
        rates = server.require_algorithm().rates
        seed = next(
            candidate
            for candidate in range(1000)
            if float(random.Random(candidate).choice(rates)) == target
        )
        outside = random.getstate()
        random.seed(seed)
        try:
            result = original_response(response, client_id)
        finally:
            random.setstate(outside)
        assert result["rate"] == target
        emit(
            "selected_rate",
            client_id=client_id,
            rate=result["rate"],
            selection_call=selection_index,
            seed=seed,
            limitation_activated=False,
        )
        return result

    server.customize_server_response = select
    original_start = mp.Process.start

    def observe_start(process: Any) -> None:
        original_start(process)
        emit(
            "child_started",
            child_pid=process.pid,
            created=psutil.Process(process.pid).create_time(),
        )

    cast(Any, mp.Process).start = observe_start
    cast(Any, base).run = observe_client_run
    server.run(client=client)


def resource_profile(model: Any) -> tuple[float, float]:
    import ptflops

    size = sys.getsizeof(pickle.dumps(model.state_dict())) / 1024**2
    macs, _ = ptflops.get_model_complexity_info(
        model, (3, 32, 32), as_strings=False, print_per_layer_stat=False, verbose=False
    )
    assert macs is not None
    flops = float(macs) / 1024**2
    assert math.isfinite(size) and math.isfinite(flops) and size > 0 and flops > 0
    return size, flops


def activated_budget(module: Any) -> None:
    import ptflops
    import pytest

    from plato.config import Config

    family = os.environ["PLATO_RETENTION_FAMILY"]
    model = module.resnet.resnet18 if family == "heterofl" else module.resnet18
    trainer = module.ServerTrainer(model=model)
    algorithm = module.Algorithm(trainer=trainer)
    records: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    original_profile = ptflops.get_model_complexity_info

    def observe_profile(
        model: Any, *args: Any, **kwargs: Any
    ) -> tuple[str | int | None, str | int | None]:
        result = original_profile(model, *args, **kwargs)
        macs = result[0]
        if macs is None:
            raise RuntimeError("Unable to compute retained-budget model complexity.")
        numeric_macs = float(macs)
        if not math.isfinite(numeric_macs) or numeric_macs <= 0:
            raise ValueError(
                "Retained-budget model complexity must be finite and positive."
            )
        queries.append({"model_rate": model.scaler.rate, "macs": numeric_macs})
        return result

    with patch.object(ptflops, "get_model_complexity_info", observe_profile):
        if family != "heterofl":
            limits = Config().parameters.limitation
            low = (limits.min_size, limits.min_flops)
            high = (limits.max_size, limits.max_flops)
            minimum = 1 / 16 if family == "fedrolex" else 0.5
            assert algorithm.choose_rate(low, model) == minimum
            if family == "fedrolex":
                with patch.object(Config().parameters.client_model, "track", True):
                    assert algorithm.choose_rate(low, model) == minimum
            assert algorithm.choose_rate(high, model) == 1.0
            for budget in ((2.7, high[1]), (high[0], 34)):
                assert algorithm.choose_rate(budget, model) == 0.25
            with pytest.raises(ValueError, match="budget"):
                algorithm.choose_rate((0, 0), model)
        for candidate_rate in (1.0, 0.75 if family != "heterofl" else 0.5):
            candidate = model(
                model_rate=candidate_rate, **Config().parameters.client_model._asdict()
            )
            measured = resource_profile(candidate)
            budget = tuple(value * 1.03 for value in measured)
            selected = algorithm.choose_rate(budget, model)
            assert 0.5 <= selected <= 1.0
            if family == "anycostfl":
                assert selected >= candidate_rate
            else:
                assert selected in algorithm.rates
            payload = algorithm.extract_weights()
            selected_model = model(
                model_rate=selected, **Config().parameters.client_model._asdict()
            )
            selected_model.load_state_dict(payload)
            actual = resource_profile(selected_model)
            assert all(
                value <= ceiling for value, ceiling in zip(actual, budget, strict=True)
            )
            loss = train_batch(selected_model)
            records.append(
                {
                    "candidate_rate": candidate_rate,
                    "profile": measured,
                    "margin": 1.03,
                    "budget": budget,
                    "selected_rate": selected,
                    "selected_profile": actual,
                    "loss": loss,
                }
            )
    assert records[1]["selected_rate"] < records[0]["selected_rate"]
    emit(
        "activated_budget", limitation_activated=True, records=records, queries=queries
    )
    emit("success")


def dlg_update(module: Any) -> None:
    import torch

    from plato.config import Config

    factory = module.get()
    assert factory is not None
    model = factory()
    inputs, labels = fixture(2).tensors
    outputs = model(inputs)
    feature_outputs, features = model.forward_feature(inputs)
    assert outputs.shape == (2, 100) and features.shape[0] == 2
    torch.testing.assert_close(outputs, feature_outputs)
    loss = train_batch(model)
    emit(
        "dlg_update",
        model_name=Config().trainer.model_name,
        datasource_overlay=Config().data.datasource,
        output_shape=list(outputs.shape),
        feature_shape=list(features.shape),
        loss=loss,
    )
    emit("success")


def selector(module: Any) -> None:
    from plato.config import Config

    family = os.environ["PLATO_RETENTION_FAMILY"]
    supported = "lenet, resnet_18" if family == "dlg" else "resnet18"
    Config().trainer = Config().trainer._replace(model_name="unknown_model")
    try:
        module.get() if family == "dlg" else module.main()
    except ValueError as error:
        message = str(error)
        assert "No such" in message and "unknown_model" in message
        assert f"Supported: {supported}" in message
        emit("selector_diagnostic", message=message)
    else:
        raise AssertionError("Unsupported selector accepted: unknown_model")
    emit("success")


def sysheterofl_round(module: Any) -> None:
    import torch

    from plato.config import Config

    factory = module.resnet.ResnetWrapper
    trainer = module.ServerTrainer(model=factory)
    algorithm = module.Algorithm(trainer=trainer)
    algorithm.initialize_arch_map(factory)
    assert len(algorithm.arch_list) == 2 and algorithm.max_loop == 1
    budget = (43, 532)
    # Preserve choose_config's actual greedy/exploration branch; seed the bounded run.
    random.seed(1234)
    selected = algorithm.choose_config(budget)
    payload = algorithm.extract_weights()
    subnet = factory(configs=selected, **Config().parameters.client_model._asdict())
    subnet.load_state_dict(payload)
    loss = train_batch(subnet)
    aggregate = algorithm.aggregation([subnet.state_dict()])
    missing = "model.layer3.2.conv1.weight"
    assert missing not in payload
    assert torch.equal(aggregate[missing], algorithm.model.state_dict()[missing])
    conv = "model.conv1.weight"
    trained = subnet.state_dict()[conv]
    width = len(trained)
    assert torch.equal(aggregate[conv][:width], trained)
    original = algorithm.model.state_dict()[conv]
    assert width < len(original)
    assert torch.equal(aggregate[conv][width:], original[width:])
    algorithm.load_weights(aggregate)
    assert all(torch.isfinite(value).all() for value in aggregate.values())
    algorithm.model.eval()
    with torch.no_grad():
        assert torch.isfinite(algorithm.model(fixture(2).tensors[0])).all()
    emit(
        "sysheterofl_subnet",
        selected=selected,
        budget=budget,
        loss=loss,
        architecture_map=algorithm.arch_list,
        resources=algorithm.size_flops_counts_dict,
        max_loop=algorithm.max_loop,
        distillation_iterations=Config().parameters.distillation.iterations,
    )
    emit("success")


def sysheterofl_search(module: Any, case: str) -> None:
    import pytest

    from plato.trainers.composable import ComposableTrainer

    factory = module.resnet.ResnetWrapper
    model = factory(configs=([2] * 4, [1.0] * 4))
    algorithm = module.Algorithm(ComposableTrainer(model=model))
    algorithm.initialize_arch_map(factory)
    smallest = ([2] * 4, [0.5, 0.5, 1.0, 1.0])
    size, cost = resource_profile(factory(configs=smallest))
    if case == "minimum":
        # The length of the serialized state can vary by a few bytes.
        assert algorithm.choose_config((size + 0.01, cost)) == smallest
    elif case == "infeasible":
        for budget in ((40.1, 316), (41, 315.75)):
            with pytest.raises(RuntimeError, match="smallest model") as exc:
                algorithm.choose_config(budget)
            for detail in (*map(str, budget), f"{size:.2f}", f"{cost:.2f}"):
                assert detail in str(exc.value)
    else:
        # Even a draw that always requests exploration must stop at max_loop.
        candidate = ([3, 2, 2, 2], [1.0] * 4)
        profile = resource_profile(factory(configs=candidate))
        with (
            patch("random.random", return_value=0.99),
            patch.object(
                algorithm, "find_new_arch", return_value=(candidate, *profile)
            ) as explore,
        ):
            assert algorithm.choose_config((50, 700)) == candidate
            assert explore.call_count == algorithm.max_loop
    emit("success")


def sysheterofl_distillation(module: Any) -> None:
    import torch

    from plato.config import Config
    from plato.trainers.composable import ComposableTrainer

    factory = module.resnet.ResnetWrapper
    model = factory(configs=([3, 2, 2, 2], [1.0] * 4))
    algorithm = module.Algorithm(ComposableTrainer(model=model))
    algorithm.model_class = factory
    server = module.Server()
    server.algorithm = algorithm
    before = clone(model.state_dict())
    gradients = []
    weight = model.model.linear.weight
    weight.register_hook(lambda grad: gradients.append(grad.clone()))
    with patch.object(model, "get_net", return_value=([2] * 4, [0.5, 0.5, 1.0, 1.0])):
        server.weights_aggregated([])
    after = model.state_dict()
    for name, buffer in model.named_buffers():
        assert torch.equal(buffer, before[name]), name
    assert not torch.equal(weight, before["model.linear.weight"])
    # Each Adam step must use only that iteration's gradient.
    expected = before["model.linear.weight"]
    optimizer = torch.optim.Adam(
        [expected], **Config().parameters.distillation.optimizer._asdict()
    )
    assert len(gradients) == 2
    for grad in gradients:
        expected.grad = grad
        optimizer.step()
    torch.testing.assert_close(weight, expected)
    conv = "model.conv1.weight"
    assert torch.equal(after[conv][32:], before[conv][32:])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    emit("success")


def main() -> None:
    from plato.config import Config

    Config()
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(1234)
    random.seed(1234)
    np.random.seed(1234)
    module = family_module()
    case = os.environ["PLATO_RETENTION_CASE"]
    if case in ("socket", "checkpoint"):
        socket_round(module)
    elif case == "trainer":
        configured_trainer(module)
    elif case in ("search", "minimum", "infeasible"):
        sysheterofl_search(module, case)
    elif case == "distillation":
        sysheterofl_distillation(module)
    elif case == "budget":
        activated_budget(module)
    elif case == "update":
        dlg_update(module)
    elif case == "selector":
        selector(module)
    elif case == "subnet":
        sysheterofl_round(module)
    elif case == "import":
        assert Path(module.__file__).resolve().is_relative_to(REPOSITORY / "examples")
        emit("entrypoint_import", module_path=module.__file__, cwd=str(Path.cwd()))
        emit("success")
    else:
        raise ValueError(f"Unknown retention case: {case}")


if __name__ == "__main__":
    main()
