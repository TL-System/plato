"""Non-IID MNIST partitioning and sampler for Favor, K-Center and FedAvg."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import SubsetRandomSampler

from plato.clients.strategies.defaults import DefaultLifecycleStrategy
from plato.config import Config


def _extract_targets(dataset: Any) -> np.ndarray:
    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = getattr(dataset, "labels", None)
    if targets is None:
        raise ValueError("Favor data split requires a dataset with targets.")
    if isinstance(targets, torch.Tensor):
        return targets.detach().cpu().numpy().astype(np.int64)
    return np.asarray(targets, dtype=np.int64)


def _compute_quotas(
    num_clients: int,
    num_classes: int,
    partition_size: int,
    dominant_share: float | str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a (num_clients, num_classes) quota matrix summing to partition_size."""
    quotas = np.zeros((num_clients, num_classes), dtype=np.int64)
    main_labels = rng.permutation(np.arange(num_clients) % num_classes)

    if dominant_share in ("two_labels", "H"):
        if num_classes < 2:
            raise ValueError("two_labels split requires at least two classes.")
        first_count = partition_size // 2
        second_count = partition_size - first_count
        seen_per_main = np.zeros(num_classes, dtype=np.int64)
        for device in range(num_clients):
            primary = int(main_labels[device])
            rank = int(seen_per_main[primary])
            seen_per_main[primary] += 1
            secondary = (primary + 1 + (rank % (num_classes - 1))) % num_classes
            quotas[device, primary] = first_count
            quotas[device, secondary] = second_count
        return quotas

    if dominant_share in ("iid", 0, 0.0):
        base = partition_size // num_classes
        rem = partition_size % num_classes
        quotas[:, :] = base
        if rem:
            demand = np.full(num_classes, num_clients * base, dtype=np.int64)
            for device in range(num_clients):
                order = rng.permutation(num_classes)
                chosen = sorted(order, key=lambda cls: int(demand[cls]))[:rem]
                for cls in chosen:
                    quotas[device, cls] += 1
                    demand[cls] += 1
        return quotas

    if not isinstance(dominant_share, (int, float)) or not 0.0 < dominant_share <= 1.0:
        raise ValueError(
            "data.dominant_share must be a number in [0, 1], 'iid', or 'two_labels', "
            f"got {dominant_share!r}."
        )

    main_count = round(partition_size * float(dominant_share))
    minor_total = partition_size - main_count
    if num_classes == 1:
        quotas[:, 0] = partition_size
        return quotas

    minor_base = minor_total // (num_classes - 1)
    minor_rem = minor_total % (num_classes - 1)
    demand = np.zeros(num_classes, dtype=np.int64)
    for device in range(num_clients):
        primary = int(main_labels[device])
        quotas[device, :] = minor_base
        quotas[device, primary] = main_count
        demand += quotas[device]

    if minor_rem:
        # Cycle offsets across complete groups of all classes so every class
        # receives the exact same total share of remainder slots.
        by_primary: list[list[int]] = [[] for _ in range(num_classes)]
        for device in range(num_clients):
            by_primary[int(main_labels[device])].append(device)
        full_groups = min(len(group) for group in by_primary)
        for rank in range(full_groups):
            base_shift = (rank * minor_rem) % (num_classes - 1)
            for primary in range(num_classes):
                device = by_primary[primary][rank]
                for step in range(minor_rem):
                    offset = 1 + ((base_shift + step) % (num_classes - 1))
                    cls = (primary + offset) % num_classes
                    quotas[device, cls] += 1
                    demand[cls] += 1
        for primary in range(num_classes):
            for device in by_primary[primary][full_groups:]:
                others = [
                    int(c) for c in rng.permutation(num_classes) if int(c) != primary
                ]
                chosen = sorted(others, key=lambda cls: int(demand[cls]))[:minor_rem]
                for cls in chosen:
                    quotas[device, cls] += 1
                    demand[cls] += 1

    return quotas


def build_client_partitions(
    targets: Sequence[int] | np.ndarray,
    total_clients: int,
    partition_size: int,
    seed: int,
    *,
    dominant_share: float | str = 0.8,
) -> dict[int, list[int]]:
    """Assign each client 1..total_clients a deterministic list of dataset indices.

    Main labels are spread evenly across clients and remaining labels evenly across
    the other classes. Images are drawn without replacement per class; if a class has
    fewer samples than total demand across all clients (as in MNIST for seven digits),
    every image of that class is assigned once before any image is reused, and no
    single client ever receives a duplicate image.
    """
    target_array = np.asarray(targets, dtype=np.int64)
    classes = sorted(set(target_array.tolist()))
    num_classes = len(classes)
    rng = np.random.default_rng(seed)

    quotas = _compute_quotas(
        total_clients, num_classes, partition_size, dominant_share, rng
    )
    client_buckets: list[list[int]] = [[] for _ in range(total_clients)]

    for class_pos, label in enumerate(classes):
        pool = rng.permutation(np.flatnonzero(target_array == label))
        pool_size = len(pool)
        cursor = 0

        for device in range(total_clients):
            needed = int(quotas[device, class_pos])
            if needed == 0:
                continue
            if needed > pool_size:
                raise ValueError(
                    f"Class {label} has {pool_size} samples, fewer than the {needed} "
                    f"needed by client #{device + 1}."
                )

            remaining = pool_size - cursor
            if needed <= remaining:
                chosen = pool[cursor : cursor + needed]
                cursor += needed
            else:
                # Exhaust every unused sample first, then refill without repeating
                # any sample already placed on this client.
                head = pool[cursor:]
                extra = needed - len(head)
                shuffled = rng.permutation(pool)
                head_set = set(head.tolist())
                fresh = [idx for idx in shuffled.tolist() if idx not in head_set]
                rest = [idx for idx in shuffled.tolist() if idx in head_set]
                pool = np.array(fresh + rest, dtype=np.int64)
                chosen = np.concatenate((head, pool[:extra]))
                cursor = extra

            client_buckets[device].extend(chosen.tolist())

    partitions: dict[int, list[int]] = {}
    for device in range(total_clients):
        indices = np.asarray(client_buckets[device], dtype=np.int64)
        partitions[device + 1] = rng.permutation(indices).tolist()
    return partitions


class FavorSampler:
    """Plato-compatible sampler returning a client's fixed non-IID subset."""

    def __init__(self, indices: list[int], seed: int, client_id: int) -> None:
        self.indices = indices
        sequence = np.random.SeedSequence([seed, client_id])
        self.random_seed = int(sequence.generate_state(1)[0])

    def num_samples(self) -> int:
        return len(self.indices)

    def get(self) -> SubsetRandomSampler:
        generator = torch.Generator().manual_seed(self.random_seed)
        return SubsetRandomSampler(self.indices, generator=generator)


class FavorLifecycleStrategy(DefaultLifecycleStrategy):
    """Attach the Favor non-IID partition for whichever client this worker plays."""

    def configure(self, context) -> None:
        super().configure(context)
        if context.datasource is None:
            return

        data_cfg = Config().data
        total_clients = int(Config().clients.total_clients)
        partition_size = int(getattr(data_cfg, "partition_size", 600))
        seed = int(getattr(data_cfg, "random_seed", 1))
        dominant_share = getattr(data_cfg, "dominant_share", 0.8)

        trainset = context.datasource.get_train_set()
        cache_key = (id(trainset), total_clients, partition_size, seed, dominant_share)
        cached = context.state.get("favor_partitions")
        if cached is None or cached[0] != cache_key:
            targets = _extract_targets(trainset)
            partitions = build_client_partitions(
                targets,
                total_clients=total_clients,
                partition_size=partition_size,
                seed=seed,
                dominant_share=dominant_share,
            )
            context.state["favor_partitions"] = (cache_key, partitions)
        else:
            partitions = cached[1]

        context.sampler = FavorSampler(
            partitions[context.client_id], seed, context.client_id
        )
