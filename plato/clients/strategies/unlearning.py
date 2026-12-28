"""Local sample deletion for Knot and FedUnlearning."""

import logging

import torch
from torch.utils.data import SubsetRandomSampler

from plato.clients.strategies.base import ClientContext
from plato.clients.strategies.defaults import DefaultLifecycleStrategy
from plato.config import Config
from plato.samplers.base import Sampler


class _RetainedPartition:
    """Filter the configured training partition, including any repeated samples."""

    def __init__(self, sampler: Sampler, ratio: float) -> None:
        indices = sampler.get().indices
        unique = list(dict.fromkeys(indices))
        self.deleted_subset_indices = sampler.rng.choice(
            unique, int(len(unique) * ratio), replace=False
        ).tolist()
        deleted = set(self.deleted_subset_indices)
        self.subset_indices = [index for index in indices if index not in deleted]
        self.random_seed = sampler.random_seed

    def get(self) -> SubsetRandomSampler:
        generator = torch.Generator().manual_seed(self.random_seed)
        return SubsetRandomSampler(self.subset_indices, generator=generator)

    def num_samples(self) -> int:
        return len(self.subset_indices)


class UnlearningLifecycleStrategy(DefaultLifecycleStrategy):
    """Apply deletion on each assignment, even on a different worker."""

    def process_server_response(
        self, context: ClientContext, server_response: dict
    ) -> None:
        clients = Config().clients
        # FedUnlearning replays rounds numbered below the deletion round.
        context.state["delete_samples"] = (
            context.client_id in clients.clients_requesting_deletion
            and (
                context.current_round >= clients.data_deletion_round
                or server_response.get("retraining", False)
            )
        )

    def configure(self, context: ClientContext) -> None:
        super().configure(context)
        if context.state.get("delete_samples"):
            ratio = Config().clients.deleted_data_ratio
            context.sampler = _RetainedPartition(context.sampler, ratio)
            logging.info(
                "[%s] Unlearning sampler deployed: %s%% of the samples were deleted.",
                context,
                ratio * 100,
            )
