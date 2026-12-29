"""The client's part of hierarchical gradient blending, lines 12 to 22."""

import logging
import time

import numpy as np
import torch
import torch.nn.functional as F
from hgb_blending import blend, normalize
from hgb_datasource import MODALITIES
from hgb_model import FUSION
from torch.utils.data import SubsetRandomSampler

from plato.clients.strategies.defaults import (
    DefaultLifecycleStrategy,
    DefaultTrainingStrategy,
)
from plato.config import Config


def random_numbers(client_id: int, *purpose: int) -> np.random.Generator:
    """Draw the same numbers for a client in every run and in every process."""
    return np.random.default_rng([Config().data.random_seed, client_id, *purpose])


def choose_modalities(client_id: int) -> list[str]:
    """Return the modalities that a client has."""
    count = getattr(Config().data, "modalities_per_client", "all")
    if count in MODALITIES:
        return [count]
    rng = random_numbers(client_id, 1)
    if count == "all":
        count = len(MODALITIES)
    elif count == "random":
        count = rng.integers(1, len(MODALITIES) + 1)
    elif count not in range(1, len(MODALITIES) + 1):
        raise ValueError(
            'data.modalities_per_client must be "all", "random", a number from 1 to '
            f"{len(MODALITIES)} or one of {list(MODALITIES)}, got {count!r}."
        )
    chosen = rng.permutation(len(MODALITIES))[:count]
    return [name for index, name in enumerate(MODALITIES) if index in chosen]


class TrainingPart:
    """The client's samples without its validation data."""

    def __init__(self, indices: list[int], seed: int):
        self.indices, self.seed = indices, seed

    def num_samples(self) -> int:
        """Return the number of samples that the client trains on."""
        return len(self.indices)

    def get(self) -> SubsetRandomSampler:
        """Return a new sampler for each round, as the samplers of Plato do."""
        generator = torch.Generator().manual_seed(self.seed)
        return SubsetRandomSampler(self.indices, generator=generator)


class HGBLifecycleStrategy(DefaultLifecycleStrategy):
    """Receive z, and prepare the modalities and the validation data of a client."""

    def process_server_response(self, context, server_response) -> None:
        context.state["z"] = server_response["z"]

    def configure(self, context) -> None:
        super().configure(context)
        if context.datasource is None:
            return
        context.trainer.model.modalities = choose_modalities(context.client_id)

        # The sampler sorts by class to some extent, so mix before dividing.
        indices = random_numbers(context.client_id, 2).permutation(
            context.sampler.get().indices
        )
        count = round(getattr(Config().data, "validation_share", 0.2) * len(indices))
        if not 0 < count < len(indices):
            raise ValueError("data.validation_share leaves a client without samples.")
        context.state["validation"] = indices[:count].tolist()
        context.sampler = TrainingPart(
            indices[count:].tolist(), context.sampler.random_seed
        )


class HGBTrainingStrategy(DefaultTrainingStrategy):
    """Train with the server's z, then derive a new one from the measured losses."""

    async def train(self, context):
        names = [*context.trainer.model.modalities, FUSION]
        received = context.state["z"]
        z = normalize({name: received[name] for name in names})
        if z is None:
            logging.info(
                "[%s] Received no weight to use. Taking equal shares.", context
            )
            z = dict.fromkeys(names, 1 / len(names))
        context.trainer.context.state["z"] = z

        rng = random_numbers(context.client_id, 3, context.current_round)
        share = getattr(Config().algorithm, "measured_share", 0.4)
        measured = [
            rng.choice(part, max(1, round(share * len(part))), replace=False).tolist()
            for part in (context.sampler.indices, context.state["validation"])
        ]
        tic = time.perf_counter()
        training_before, validation_before = self._losses(context, measured)
        measuring_time = time.perf_counter() - tic
        report, weights = await super().train(context)
        tic = time.perf_counter()
        training_after, validation_after = self._losses(context, measured)
        report.training_time += measuring_time + time.perf_counter() - tic

        generalization = {
            name: validation_before[name] - validation_after[name] for name in names
        }
        overfitting = {
            name: (validation_after[name] - training_after[name])
            - (validation_before[name] - training_before[name])
            for name in names
        }
        if getattr(Config().algorithm, "blend_modalities", True):
            blended = blend(generalization, overfitting)
            if blended is None:
                logging.info(
                    "[%s] No loss generalized better, or one is not finite. "
                    "Keeping the received weights.",
                    context,
                )
            else:
                z = blended

        report.epochs = getattr(Config().trainer, "epochs", 1)  # for FedNova
        report.z = z
        # The change of a weighted sum of losses is the weighted sum of the changes.
        report.delta_g = sum(z[name] * generalization[name] for name in names)
        report.delta_o = sum(z[name] * overfitting[name] for name in names)
        return report, weights

    @staticmethod
    @torch.no_grad()
    def _losses(context, parts: list[list[int]]) -> list[dict[str, float]]:
        """Return the losses of the current model on each part of the data."""
        device = context.trainer.device
        model = context.trainer.model.to(device).eval()
        results = []
        for indices in parts:
            inputs, labels = (item.to(device) for item in context.trainset[indices])
            results.append(
                {
                    name: F.cross_entropy(outputs, labels).item()
                    for name, outputs in model.predictions(inputs).items()
                }
            )
        # A training process of its own must not receive a model on the GPU.
        model.cpu()
        return results
