"""Utilities for sampling local datasets."""

from collections.abc import Iterable
from typing import Any

import numpy as np
from torch.utils.data import Sampler, SubsetRandomSampler


def resolve_sampler(sampler: Any) -> Any:
    """Return the rows that a sampler selects, or None for the whole dataset.

    Only a missing sampler means the whole dataset, never one that returns nothing
    by mistake. An empty selection is valid.
    """
    if sampler is None or isinstance(sampler, Sampler):
        return sampler
    get = getattr(sampler, "get", None)
    rows = get() if callable(get) else sampler
    if not isinstance(rows, Iterable):
        raise TypeError(
            f"The sampler {type(sampler).__name__} selects no rows. Its get() must "
            "return a PyTorch sampler or the indices of the rows."
        )
    return rows


def torch_sampler(sampler: Any) -> Any:
    """Return what a PyTorch loader takes as its sampler, or None for all rows.

    A list or a range gets a random order. A PyTorch sampler, and whatever a Plato
    sampler returns, keep their own.
    """
    if isinstance(sampler, (list, range)):
        return SubsetRandomSampler(sampler)
    return resolve_sampler(sampler)


def count_samples(sampler: Any, dataset: Any) -> int:
    """Return the number of rows of a client, its weight in the aggregation."""
    if sampler is None:
        return len(dataset) if hasattr(dataset, "__len__") else 0
    count = getattr(sampler, "num_samples", None)
    number = count() if callable(count) else None
    return len(resolve_sampler(sampler)) if number is None else int(number)


def shuffle_for_round(sampler, *rounds: int) -> None:
    """Give each round its own data order.

    Plato samplers restart from one seed whenever they are asked for a PyTorch
    sampler. It already holds the client's samples, so only their order changes.
    """
    generator = getattr(sampler, "generator", None)
    if generator is not None:
        seeds = np.random.SeedSequence([generator.initial_seed(), *rounds])
        generator.manual_seed(int(seeds.generate_state(1)[0]))


def extend_indices(indices, required_total_size):
    """Extend the indices to obtain the required total size
    by duplicating the indices"""
    if required_total_size < 0:
        raise ValueError("required_total_size must be nonnegative.")
    if len(indices) == 0 and required_total_size > 0:
        raise ValueError("Cannot extend empty dataset indices to a positive size.")
    # add extra samples to make it evenly divisible, if needed
    if len(indices) < required_total_size:
        while len(indices) < required_total_size:
            indices += indices[: (required_total_size - len(indices))]
    else:
        indices = indices[:required_total_size]
    assert len(indices) == required_total_size

    return indices


def generate_left_classes_pool(
    anchor_classes, all_classes, keep_anchor_size=1, rng=None
):
    """Generate classes pool by 1. removng anchor classes from the all classes
    2. randomly select 'keep_anchor_size' from anchor classes to the left
    class pool."""

    if not anchor_classes:
        return all_classes
    rng = np.random if rng is None else rng

    # obtain subset classes from the anchor class
    left_anchor_classes = rng.choice(
        anchor_classes, size=keep_anchor_size, replace=False
    )
    # remove the anchor classes from the whole classes
    left_classes_id_list = [
        class_id for class_id in all_classes if class_id not in anchor_classes
    ]

    # combine the left anchor classes and the left whole classes to
    #  obtain the left classes pool for global classes assignmenr
    left_classes_id_list = left_anchor_classes.tolist() + left_classes_id_list

    return left_classes_id_list


def assign_fully_classes(dataset_labels, dataset_classes, num_clients, client_id):
    """Assign full classes to each client"""

    # define the client_id to sample index mapper
    clients_dataidx_map = {
        client_id: np.ndarray(0, dtype=np.int64) for client_id in range(num_clients)
    }

    dataset_labels = np.array(dataset_labels)

    for class_id in dataset_classes:
        idx_k = np.where(dataset_labels == class_id)[0]

        # the samples of each class is evenly assigned to this client
        split = np.array_split(idx_k, num_clients)
        for partition_id in range(num_clients):
            clients_dataidx_map[partition_id] = np.append(
                clients_dataidx_map[partition_id], split[partition_id]
            )
    return clients_dataidx_map


def assign_sub_classes(
    dataset_labels,
    dataset_classes,
    num_clients,
    per_client_classes_size,
    anchor_classes=None,
    consistent_clients=None,
    keep_anchor_classes_size=None,
    rng=None,
):
    """Assign subset of classes to each client and assign corresponding samples of classes

    Args:
        dataset_labels (list): a list of lables of global samples
        dataset_classes (list): a list containing classes of the dataset
        num_clients (int): total number of clients for classes assignment
        per_client_classes_size (int): the number of classes assigned to each client
        anchor_classes (list, default []): subset of classes assigned to "consistent_clients"
        consistent_clients (list, default []): subset of classes containing same classes
        keep_anchor_classes_size (list, default None): how many classes in anchor are utilized
                                                    in the class pool for global classes
                                                    assignment.
    """
    rng = np.random if rng is None else rng
    # define the client_id to sample index mapper
    clients_dataidx_map = {
        client_id: np.ndarray(0, dtype=np.int64) for client_id in range(num_clients)
    }
    dataset_labels = np.array(dataset_labels)

    classes_assigned_count = {cls_i: 0 for cls_i in dataset_classes}
    clients_contain_classes = {cli_i: [] for cli_i in range(num_clients)}

    anchor_classes = list(anchor_classes or [])

    for client_id in range(num_clients):
        if consistent_clients is not None and client_id in consistent_clients:
            current_assigned_cls = anchor_classes
            for assigned_cls in current_assigned_cls:
                classes_assigned_count[assigned_cls] += 1
        else:
            left_classes_id_list = generate_left_classes_pool(
                anchor_classes=anchor_classes,
                all_classes=dataset_classes,
                keep_anchor_size=keep_anchor_classes_size,
                rng=rng,
            )

            num_classes = len(left_classes_id_list)
            if not 0 < per_client_classes_size <= num_classes:
                raise ValueError(
                    "Requested classes exceed the available class pool "
                    f"({num_classes})."
                )
            current_assigned_cls_idx = client_id % num_classes
            assigned_cls = left_classes_id_list[current_assigned_cls_idx]
            current_assigned_cls = [assigned_cls]
            classes_assigned_count[assigned_cls] += 1
            j = 1
            while j < per_client_classes_size:
                # ind = np.random.randint(0, max_class_id)
                ind = rng.choice(left_classes_id_list, size=1)[0]
                if ind not in current_assigned_cls:
                    j = j + 1
                    current_assigned_cls.append(ind)
                    classes_assigned_count[ind] += 1
        clients_contain_classes[client_id] = current_assigned_cls

    for class_id in dataset_classes:
        # skip if this class is never assinged to any clients
        if classes_assigned_count[class_id] == 0:
            continue

        idx_k = np.where(dataset_labels == class_id)[0]

        # the samples of current class are evenly assigned to the corresponding clients
        split = np.array_split(idx_k, classes_assigned_count[class_id])
        ids = 0
        for client_id in range(num_clients):
            if class_id in clients_contain_classes[client_id]:
                clients_dataidx_map[client_id] = np.append(
                    clients_dataidx_map[client_id], split[ids]
                )
                ids += 1
    return clients_dataidx_map


def create_dirichlet_skew(
    total_size,  # the totoal size to generate partitions
    concentration,  # the beta of the dirichlet dictribution
    number_partitions,  # number of partitions
    min_partition_size=None,  # minimum required size for partitions
    is_extend_total_size=False,
    rng=None,
):
    """Create the distribution skewness based on the dirichlet distribution

    Note:
        is_extend_total_size (boolean) determines whether to generate the
         partitions satisfying min_partition_size by directly extending
         the total data size.
    """
    rng = np.random if rng is None else rng
    if total_size <= 0 or number_partitions <= 0:
        raise ValueError(
            "Dirichlet skew requires positive data size and partition count."
        )
    if concentration <= 0 or not np.isfinite(concentration):
        raise ValueError("Dirichlet concentration must be finite and positive.")
    if min_partition_size is not None and min_partition_size != 0:
        if min_partition_size < 0:
            raise ValueError("min_partition_size must be nonnegative.")
        if (
            not is_extend_total_size
            and (
                min_partition_size * number_partitions > total_size
                or (
                    number_partitions > 1
                    and min_partition_size * number_partitions == total_size
                )
            )
        ):
            raise ValueError(
                "Minimum partition sizes are infeasible for the dataset size."
            )
        if not is_extend_total_size:
            min_size = 0
            while min_size < min_partition_size:
                proportions = rng.dirichlet(
                    np.repeat(concentration, number_partitions)
                )

                proportions = proportions / proportions.sum()
                min_size = np.min(proportions * total_size)

        else:  # extend the total size to satisfy the minimum requirement
            minimum_proportion_bound = float(min_partition_size / total_size)

            proportions = rng.dirichlet(
                np.repeat(concentration, number_partitions)
            )

            proportions = proportions / proportions.sum()

            # set the proportion to satisfy the minimum size
            def set_min_bound(proportion):
                if proportion > minimum_proportion_bound:
                    return proportion
                else:
                    return minimum_proportion_bound

            proportions = list(map(set_min_bound, proportions))

    else:
        proportions = rng.dirichlet(np.repeat(concentration, number_partitions))

    return proportions
