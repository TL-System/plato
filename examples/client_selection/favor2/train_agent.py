"""Practice on simulated clients and fit a fresh Favor 2 agent to group rewards."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import torch
from favor2_agent import Agent, features, layer_features, normalize_contact
from favor2_data import DataSource
from favor2_server import check_config
from favor2_simulator import Settings, Simulator, average
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.data import DataLoader

from plato.config import Config
from plato.models import registry

RANDOM_GROUPS = 50


class Samples(NamedTuple):
    """States, ordered groups within each state, and one reward per group."""

    state: Tensor
    groups: Tensor
    reward: Tensor


def rewards(accuracy: Tensor) -> Tensor:
    """Compare each group's accuracy in percent to random groups of the same state."""
    baseline = accuracy[:, :RANDOM_GROUPS]
    scale = baseline.std(1, keepdim=True).clamp_min(0.05)
    return ((accuracy - baseline.mean(1, keepdim=True)) / scale).clamp(-4, 4)


def learn_step(
    agent: Agent,
    optimizer: torch.optim.Optimizer,
    state: Tensor,
    groups: Tensor,
    reward: Tensor,
) -> Tensor:
    """Regress every pick onto its finished group's one-round reward."""
    scores = agent.path(state, groups)
    loss = nn.functional.smooth_l1_loss(scores, reward[..., None].expand_as(scores))
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
    optimizer.step()
    return loss.detach()


def _learn(
    agent: Agent, optimizer: torch.optim.Optimizer, samples: Samples, steps: int
) -> None:
    state, groups, reward = samples
    for _ in range(steps):
        rows = torch.randint(len(state), (16,), device=state.device)
        choices = torch.randint(groups.size(1), (16, 64), device=state.device)
        picks = groups[rows[:, None], choices]
        order = torch.rand(picks.shape, device=state.device).argsort(-1)
        learn_step(
            agent,
            optimizer,
            state[rows].float(),
            picks.gather(-1, order),
            reward[rows[:, None], choices],
        )


def _crowd(
    runs: int,
    devices: int,
    k: int,
    previous: Tensor | None,
    generator: torch.Generator,
) -> Tensor:
    """Keep the preceding group and fill the candidate pool at random."""
    size = min(devices, max(40, k))
    draw = torch.rand(runs, devices, device=generator.device, generator=generator)
    candidates = draw.topk(size, 1).indices
    if previous is None:
        return candidates
    free = ~(candidates[:, :, None] == previous[:, None]).any(2)
    extra = free.float().topk(size - k, 1).indices
    return torch.cat((previous, candidates.gather(1, extra)), 1)


def _scored_groups(
    agent: Agent,
    state: Tensor,
    random: Tensor,
    first_round: bool,
    generator: torch.Generator,
) -> Tensor:
    """Fifty random groups, fifty agent groups and ten around the previous group."""
    runs, _, k = random.shape
    proposals = torch.cat(
        [
            agent.pick(
                state,
                k,
                groups=count,
                random_first=count != 1,
                epsilon=epsilon,
                generator=generator,
            )
            for count, epsilon in ((1, 0.0), (14, 0.0), (15, 0.1), (20, 0.3))
        ],
        1,
    )
    if first_round:
        nearby = proposals[:, 1:11]
    else:
        # The preceding group occupies the first k slots in the candidate pool.
        nearby = torch.arange(k, device=state.device).expand(runs, 10, -1).clone()
        keep = k // 2
        draw = torch.rand(
            runs, 9, state.size(1) - keep, device=state.device, generator=generator
        )
        nearby[:, 1:, keep:] = keep + draw.topk(k - keep, 2).indices
    return torch.cat((random, proposals, nearby), 1)


def practice(
    sim: Simulator, agent: Agent, generator: torch.Generator, batch: int
) -> Iterator[Samples]:
    """Run one batch of independent splits, scoring a rotating subset of rounds."""
    settings = sim.settings
    runs, devices, k = (
        settings.splits_per_batch,
        settings.total_clients,
        settings.per_round,
    )
    first_seed = 10_000 + batch * runs
    seeds = range(first_seed, first_seed + runs)
    order = torch.Generator(sim.device).manual_seed(9000 + first_seed)
    partitions = torch.stack([sim.split(seed) for seed in seeds])
    model = sim.start(seeds)
    start = sim.last_layer(model)
    bias = sim.layer.bias is not None
    first = sim.last_layer(sim.train(model, partitions, order, contact=True))
    contact = normalize_contact(
        layer_features(first, start[:, None], sim.layer.out_features, bias=bias)
    )
    last = torch.full((runs, devices), -1.0, device=sim.device)
    counts = torch.zeros_like(last)
    rows = torch.arange(runs, device=sim.device)
    previous = None
    for t in range(settings.rounds):
        state = features(
            contact, sim.last_layer(model), start, last, counts, t, k, bias=bias
        )
        explore = torch.rand(runs, device=sim.device, generator=generator) < max(
            0.3, 1 - batch / 4
        )
        crowd = _crowd(runs, devices, k, previous, generator)
        # Normalize over all devices before restricting the network to this crowd.
        state = state[rows[:, None], crowd]
        random = (
            torch.rand(
                runs,
                RANDOM_GROUPS,
                crowd.size(1),
                device=sim.device,
                generator=generator,
            )
            .topk(k, 2)
            .indices
        )
        if t % settings.score_every == batch % settings.score_every:
            groups = _scored_groups(agent, state, random, t == 0, generator)
            trained = sim.train(model, partitions[rows[:, None], crowd], order)
            reward = rewards(sim.accuracy(trained, groups))
            yield Samples(state.half(), groups, reward)
            # Reuse the trained models of one random or first-pick-random group.
            chosen = groups[rows, (~explore).long() * (RANDOM_GROUPS + 1)]
            previous = crowd.gather(1, chosen)
            model = average(
                {key: value[rows[:, None], chosen] for key, value in trained.items()}
            )
        else:
            proposal = agent.pick(state, k, generator=generator, random_first=True)
            chosen = torch.where(explore[:, None], random[:, 0], proposal[:, 0])
            previous = crowd.gather(1, chosen)
            model = average(
                sim.train(model, partitions[rows[:, None], previous], order)
            )
        last[rows[:, None], previous] = t + 1
        counts[rows[:, None], previous] += 1


def fit(samples: Samples, steps: int = 4000) -> Agent:
    """Fit a new network on all practice states, starting from seed zero."""
    torch.manual_seed(0)
    agent = Agent().to(samples.state.device)
    optimizer = torch.optim.Adam(agent.parameters())
    completed = 0
    for end, rate in ((steps // 2, 0.001), (3 * steps // 4, 0.0003), (steps, 0.0001)):
        optimizer.param_groups[0]["lr"] = rate
        _learn(agent, optimizer, samples, end - completed)
        completed = end
    return agent


def train_agent(sim: Simulator) -> Agent:
    """Improve proposals between batches, then discard the practice network."""
    torch.manual_seed(0)
    agent = Agent().to(sim.device)
    generator = torch.Generator(sim.device).manual_seed(0)
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.001)
    settings = sim.settings
    memory = []
    for batch in range(settings.batches):
        memory.extend(practice(sim, agent, generator, batch))
        samples = Samples(
            torch.cat([item.state for item in memory]),
            torch.cat([item.groups for item in memory]),
            torch.cat([item.reward for item in memory]),
        )
        _learn(agent, optimizer, samples, settings.practice_steps)
        print(
            f"Practice batch {batch + 1}/{settings.batches}, {len(samples.state)} states",
            flush=True,
        )
    return fit(samples, settings.fit_steps)


def training_settings() -> Settings:
    """Read the federated settings and the study's dataset-specific schedule."""
    config = Config()
    options = config.server.get("favor2", {})
    schedule = options.get("practice", {})
    fashion = config.data.dataset_name == "FashionMNIST"
    if config.trainer.optimizer != "SGD" or config.parameters.optimizer.get(
        "weight_decay"
    ):
        raise ValueError("Favor 2 practice uses SGD without weight decay.")
    return Settings(
        total_clients=config.clients.total_clients,
        per_round=config.clients.per_round,
        partition_size=config.data.partition_size,
        concentration=config.data.concentration,
        epochs=config.trainer.epochs,
        batch_size=config.trainer.batch_size,
        lr=config.parameters.optimizer.lr,
        momentum=config.parameters.optimizer.get("momentum", 0.0),
        contact_batches=options.get("contact_batches", 10),
        layer=options.get("layer"),
        splits_per_batch=schedule.get("splits_per_batch", 10),
        batches=schedule.get("batches", 9 if fashion else 11),
        rounds=schedule.get("rounds", 60 if fashion else 40),
        score_every=schedule.get("score_every", 6 if fashion else 4),
        practice_steps=schedule.get("practice_steps", 300),
        fit_steps=schedule.get("fit_steps", 4000),
    )


def save_agent(
    agent: Agent,
    path: Path,
    settings: Settings,
    dataset: str,
    model: str,
    server_images: int,
) -> None:
    """Keep the training recipe with the network, without saving any images."""
    recipe = asdict(settings) | {"server_images": server_images, "seed": 0}
    metadata = {
        "algorithm": "mc",
        "dataset": dataset,
        "model": model,
        "settings": json.dumps(recipe, sort_keys=True),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(agent.cpu().state_dict(), path, metadata=metadata)


def main() -> None:
    """Train on the server's share of the training set only."""
    check_config()
    config = Config()
    settings = training_settings()
    config.data.load_test = False
    trainset = DataSource(server=True).get_train_set()
    images, labels = next(iter(DataLoader(trainset, batch_size=len(trainset))))
    device = config.device()
    sim = Simulator(registry.get, images.to(device), labels.to(device), settings)
    agent = train_agent(sim)
    dataset = config.data.dataset_name
    path = config.server.get("favor2", {}).get(
        "agent_path", f"favor2/{dataset.lower()}-agent.safetensors"
    )
    output = Path(config.params["base_path"]) / path
    save_agent(
        agent, output, settings, dataset, config.trainer.model_name, len(trainset)
    )
    print(f"Saved Favor 2 agent to {output}")


if __name__ == "__main__":
    main()
