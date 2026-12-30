"""Batched local SGD for the simulated clients of the Favor 2 server."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from favor2_client import linear_layer
from torch import Tensor, nn
from torch.func import functional_call, vmap

type Weights = dict[str, Tensor]


def average(models: Weights) -> Weights:
    """Average equal-sized clients along axis one, preserving buffer types."""
    return {
        key: value.mean(1, dtype=torch.float32).to(value.dtype)
        for key, value in models.items()
    }


@dataclass(frozen=True)
class Settings:
    """Federated training settings and the schedule for practice and fitting."""

    total_clients: int = 100
    per_round: int = 10
    partition_size: int = 600
    concentration: float = 0.1
    epochs: int = 5
    batch_size: int = 10
    lr: float = 0.01
    momentum: float = 0.5
    contact_batches: int = 10
    layer: str | None = None
    splits_per_batch: int = 10
    batches: int = 11
    rounds: int = 40
    score_every: int = 4
    practice_steps: int = 300
    fit_steps: int = 4000

    def __post_init__(self) -> None:
        if not 1 <= self.per_round <= self.total_clients:
            raise ValueError("clients.per_round must fit the client population.")
        if (
            min(
                self.splits_per_batch,
                self.batches,
                self.rounds,
                self.score_every,
                self.practice_steps,
                self.fit_steps,
            )
            < 1
        ):
            raise ValueError("Favor 2 practice counts must be positive.")


class Simulator:
    """Each split starts from one model. Each device trains its own copy."""

    def __init__(
        self,
        factory: Callable[[], nn.Module],
        images: Tensor,
        labels: Tensor,
        settings: Settings,
    ) -> None:
        self.factory = factory
        self.settings = settings
        self.device = images.device
        self.images, self.labels = images, labels
        self.pool_size = len(images) * 4 // 5
        self.classes = int(labels[: self.pool_size].max()) + 1
        if not 0 < settings.partition_size <= self.pool_size:
            raise ValueError("A partition must fit in the server's practice images.")
        self.model = factory().to(self.device)
        self.layer = linear_layer(self.model, settings.layer)
        self.layer_keys = [
            name
            for name, p in self.model.named_parameters()
            if p is self.layer.weight or p is self.layer.bias
        ]
        self.predict = vmap(self._call, randomness="different")

    def _call(self, weights: Weights, images: Tensor) -> Tensor:
        return functional_call(self.model, weights, (images,))

    def start(self, seeds: Sequence[int]) -> Weights:
        """Give each split its own seeded initialization without reseeding the agent."""
        models = []
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                torch.random.default_generator.manual_seed(seed)
                models.append(self.factory().state_dict())
        return {
            key: torch.stack([model[key] for model in models]).to(self.device)
            for key in models[0]
        }

    def split(self, seed: int) -> Tensor:
        """Draw images without replacement from the practice pool by Gumbel top-k."""
        settings = self.settings
        shares = np.random.default_rng(seed).dirichlet(
            np.repeat(settings.concentration, self.classes), settings.total_clients
        )
        log_shares = torch.as_tensor(shares, device=self.device).clamp_min(1e-30).log()
        weights = log_shares[:, self.labels[: self.pool_size]]
        generator = torch.Generator(self.device).manual_seed(seed)
        uniform = torch.rand(
            weights.shape, device=self.device, generator=generator, dtype=torch.double
        )
        scores = weights - (-uniform.clamp_min(1e-300).log()).log()
        return scores.topk(settings.partition_size, 1).indices

    def last_layer(self, weights: Weights) -> Tensor:
        """Return the same flat layer as the real clients, with any batch axes."""
        rows = weights[self.layer_keys[0]].flatten(-2)
        if self.layer.bias is None:
            return rows
        return torch.cat((rows, weights[self.layer_keys[1]]), -1)

    def train(
        self,
        start: Weights,
        partitions: Tensor,
        generator: torch.Generator,
        *,
        contact: bool = False,
    ) -> Weights:
        """Train on [split, device, image] indices in batches of at most 100 models."""
        self.model.train()
        runs, devices, size = partitions.shape
        rows = torch.arange(runs, device=self.device).repeat_interleave(devices)
        settings = self.settings
        per_epoch = math.ceil(size / settings.batch_size)
        steps = settings.contact_batches if contact else settings.epochs * per_epoch
        chunks = []
        for ids, own in zip(rows.split(100), partitions.flatten(0, 1).split(100)):
            state = {key: value[ids] for key, value in start.items()}
            parameters = [
                state[key].requires_grad_()
                for key, p in self.model.named_parameters()
                if p.requires_grad
            ]
            optimizer = torch.optim.SGD(
                parameters, lr=settings.lr, momentum=settings.momentum
            )
            for completed in range(0, steps, per_epoch):
                order = torch.rand(
                    own.shape, device=self.device, generator=generator
                ).argsort(1)
                limit = (steps - completed) * settings.batch_size
                indices = own.gather(1, order[:, :limit])
                for batch in indices.split(settings.batch_size, 1):
                    optimizer.zero_grad()
                    output = self.predict(state, self.images[batch])
                    # Mean over images, sum over models. Each model has its own SGD.
                    loss = nn.functional.cross_entropy(
                        output.flatten(0, 1),
                        self.labels[batch].flatten(),
                        reduction="sum",
                    )
                    (loss / batch.size(1)).backward()
                    optimizer.step()
            chunks.append({key: value.detach() for key, value in state.items()})
        return {
            key: torch.cat([chunk[key] for chunk in chunks]).unflatten(
                0, (runs, devices)
            )
            for key in start
        }

    @torch.no_grad()
    def accuracy(self, trained: Weights, groups: Tensor) -> Tensor:
        """Score group averages on the held-out last fifth of the server images."""
        self.model.eval()
        images = self.images[self.pool_size :]
        labels = self.labels[self.pool_size :]
        results = []
        for run, choices in enumerate(groups):
            parts = []
            for group in choices.split(100):
                models = average(
                    {key: value[run, group] for key, value in trained.items()}
                )
                correct = []
                for x, y in zip(images.split(500), labels.split(500)):
                    output = self.predict(models, x.expand(len(group), *x.shape))
                    correct.append(output.argmax(-1) == y)
                # The study recorded two interleaved halves in percentage points.
                halves = 2 if len(labels) % 2 == 0 else 1
                hits = torch.cat(correct, 1).reshape(len(group), -1, halves)
                parts.append((hits.float().mean(1) * 100).mean(1))
            results.append(torch.cat(parts))
        return torch.stack(results)
