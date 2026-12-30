"""Favor 2 state and device scores. The leading dimension indexes independent runs."""

import math

import torch
from torch import Tensor, nn


def layer_features(
    weights: Tensor, start: Tensor, classes: int, *, bias: bool = True
) -> Tensor:
    """Read a flat linear layer (weight rows, then biases) against its start."""
    delta = weights - start
    if bias:
        db = delta[..., -classes:]
        weights, start = weights[..., :-classes], start[..., :-classes]
        delta = delta[..., :-classes]
    else:
        db = delta.new_zeros(*delta.shape[:-1], classes)
    rows = (classes, -1)
    dw = delta.unflatten(-1, rows)
    norm = weights.unflatten(-1, rows).norm(dim=-1)
    initial_norm = start.unflatten(-1, rows).norm(dim=-1)
    raw = torch.stack((db, dw.mean(-1), dw.norm(dim=-1), norm - initial_norm), -1)
    centered = raw - raw.mean(-2, keepdim=True)
    relative = raw / raw.abs().amax(-2, keepdim=True).clamp_min(1e-9)
    return torch.cat((raw, centered, relative), -1)


def _normalize(values: Tensor, dims: tuple[int, ...]) -> Tensor:
    if math.prod(values.size(dim) for dim in dims) == 1:
        return torch.zeros_like(values)
    std = values.std(dims, keepdim=True).clamp_min(1e-9)
    return (values - values.mean(dims, keepdim=True)) / std


def normalize_contact(contact: Tensor) -> Tensor:
    """Scale the twelve fixed columns once across all devices and classes."""
    return _normalize(contact, (-3, -2))


def features(
    contact: Tensor,
    current: Tensor,
    start: Tensor,
    last: Tensor,
    counts: Tensor,
    finished: int,
    k: int,
    *,
    bias: bool = True,
) -> Tensor:
    """Append training history, global changes and time to the scaled contact."""
    runs, devices, classes, _ = contact.shape
    never = last < 0
    age = torch.where(never, 0.0, torch.log1p(finished - last))
    history = torch.stack((age, never, counts / (1 + finished * k / devices)), -1)
    change = layer_features(current, start, classes, bias=bias)[..., :3]
    global_state = _normalize(change, (-2,))
    return torch.cat(
        (
            contact,
            history[:, :, None].expand(-1, -1, classes, -1),
            global_state[:, None].expand(-1, devices, -1, -1),
            contact.new_full((runs, devices, classes, 1), math.log1p(finished) / 4),
        ),
        -1,
    )


def _network(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, outputs))


class Agent(nn.Module):
    """Share the same network across devices and classes, in any order."""

    def __init__(self) -> None:
        super().__init__()
        self.a = _network(19, 32)
        self.b = _network(96, 32)
        self.phi = _network(129, 64)
        self.rho = _network(128, 1)

    def encode(self, state: Tensor) -> Tensor:
        """Give each class the mean and maximum over its device's classes."""
        local = self.a(state).relu()
        mean = local.mean(-2, keepdim=True).expand_as(local)
        maximum = local.amax(-2, keepdim=True).expand_as(local)
        return self.b(torch.cat((local, mean, maximum), -1))

    def score(
        self, device: Tensor, group: Tensor, crowd: Tensor, picked: int | Tensor, k: int
    ) -> Tensor:
        """Score each addition given the sum so far and the mean over all devices."""
        progress = torch.as_tensor(picked, device=device.device, dtype=device.dtype)
        progress = (progress / k)[..., None, None].expand(*device.shape[:-1], 1)
        values = self.phi(
            torch.cat((device, group / k, (group + device) / k, crowd, progress), -1)
        )
        pooled = torch.cat((values.mean(-2), values.amax(-2)), -1)
        return self.rho(pooled).squeeze(-1)

    @torch.no_grad()
    def pick(
        self,
        state: Tensor,
        k: int,
        *,
        groups: int = 1,
        generator: torch.Generator | None = None,
        random_first: bool = False,
        epsilon: float = 0.0,
    ) -> Tensor:
        """Pick distinct devices in order. Only practice supplies a generator."""
        runs, devices, classes, _ = state.shape
        if not 1 <= k <= devices:
            raise ValueError(f"Favor 2 group size must be between 1 and {devices}.")
        encoded = self.encode(state)
        candidates = encoded[:, None].expand(-1, groups, -1, -1, -1)
        crowd = encoded.mean(1)[:, None, None].expand_as(candidates)
        total = encoded.new_zeros(runs, groups, classes, encoded.size(-1))
        used = torch.zeros(runs, groups, devices, dtype=torch.bool, device=state.device)
        rows = torch.arange(runs, device=state.device)[:, None]
        picks = []
        for step in range(k):
            group = total[:, :, None].expand_as(candidates)
            scores = self.score(candidates, group, crowd, step, k)
            if generator is not None:
                noise = torch.rand(
                    scores.shape, device=state.device, generator=generator
                )
                draw = torch.rand(
                    runs, groups, 1, device=state.device, generator=generator
                )
                explore = (draw < epsilon) | (random_first and step == 0)
                scores = torch.where(explore, noise, scores)
            choice = scores.masked_fill(used, -torch.inf).argmax(-1)
            used.scatter_(2, choice[..., None], True)
            total = total + encoded[rows, choice]
            picks.append(choice)
        return torch.stack(picks, -1)

    def path(self, state: Tensor, groups: Tensor) -> Tensor:
        """Score each pick given only the preceding picks in its ordered group."""
        encoded = self.encode(state)
        runs, _, k = groups.shape
        rows = torch.arange(runs, device=state.device)[:, None, None]
        chosen = encoded[rows, groups]
        before = chosen.cumsum(2) - chosen
        crowd = encoded.mean(1)[:, None, None].expand_as(chosen)
        return self.score(
            chosen, before, crowd, torch.arange(k, device=state.device), k
        )
