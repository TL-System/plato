"""PyTorch data loaders for a client's partition."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
from torch.utils.data import DataLoader, Sampler, SubsetRandomSampler

from plato.trainers.strategies.base import DataLoaderStrategy, TrainingContext

CollateFn = Callable[[list[Any]], Any]


def _context_uses_cuda(context: TrainingContext) -> bool:
    """Return True if the training context targets a CUDA device."""
    device = getattr(context, "device", None)
    if isinstance(device, torch.device):
        return device.type == "cuda"
    if device is None:
        return torch.cuda.is_available()
    return str(device).startswith("cuda")


class DefaultDataLoaderStrategy(DataLoaderStrategy):
    """Use the client's sampler when present, otherwise allow shuffling.

    Prefetching and persistent workers require a positive number of workers.
    """

    collate_fn: CollateFn | None = None

    def __init__(
        self,
        num_workers: int = 0,
        pin_memory: bool | None = False,
        drop_last: bool = False,
        shuffle: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
    ) -> None:
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor

    def create_train_loader(
        self, trainset, sampler, batch_size: int, context: TrainingContext
    ) -> DataLoader:
        """Preserve the order of a PyTorch sampler or resolve a Plato sampler."""
        shuffle = sampler is None and self.shuffle
        if isinstance(sampler, (list, range)):
            sampler = SubsetRandomSampler(sampler)
        elif not isinstance(sampler, Sampler) and hasattr(sampler, "get"):
            sampler = sampler.get()

        if sampler is None and not shuffle:
            logging.warning("No training sampler. Using SequentialSampler.")

        return DataLoader(
            trainset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory is not False and _context_uses_cuda(context),
            drop_last=self.drop_last,
            persistent_workers=self.num_workers > 0 and self.persistent_workers,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            collate_fn=self.collate_fn,
        )


class CustomCollateFnDataLoaderStrategy(DefaultDataLoaderStrategy):
    """Collate the samples of each batch with a user-supplied function."""

    def __init__(
        self,
        collate_fn: CollateFn,
        num_workers: int = 0,
        pin_memory: bool | None = False,
        drop_last: bool = False,
    ) -> None:
        super().__init__(
            num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last
        )
        self.collate_fn = collate_fn
