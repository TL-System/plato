"""Whole federated runs, many at once. A policy gives for every run the group of the
round from what the server knows."""

import argparse
import json
import time

from sim import *


def last_layer(w, g):
    """Per device and class: change of the bias, of the mean weight, of the norm of the
    class's row and of the row itself; raw, centred over the classes, scaled by the
    largest."""
    a, b = w[..., -850:-10].unflatten(-1, (10, 84)), w[..., -10:]
    ga, gb = g[..., -850:-10].unflatten(-1, (10, 84)), g[..., -10:]
    f = torch.stack(
        [
            b - gb,
            (a - ga).mean(-1),
            (a - ga).norm(dim=-1),
            a.norm(dim=-1) - ga.norm(dim=-1),
        ],
        -1,
    )
    return torch.cat(
        [
            f,
            f - f.mean(-2, keepdim=True),
            f / f.abs().amax(-2, keepdim=True).clamp_min(1e-9),
        ],
        -1,
    )


def first_contact(D, w0, own, gen, batches=10):
    """Change of the last layer of every device after a few batches from the start
    model."""
    return last_layer(train(D, w0.expand(len(own), P), own, gen, batches=batches), w0)


def make_reader(D, w0, seed, gen, batches=10, n=300):
    """The rule's reader: learns label mixes from the first contact on devices simulated
    with the server's images. Never given to the agent of Favor 2."""
    q = np.random.default_rng(500 + seed)
    sh = torch.tensor(
        np.array(
            [
                q.dirichlet(np.repeat(np.exp(q.uniform(np.log(0.05), 0)), 10))
                for _ in range(n)
            ]
        ),
        device=dev,
    )
    own = D.draw(sh, D.learn, 500 + seed)
    f, t = first_contact(D, w0, own, gen, batches), D.counts(own) / 600
    m, sd = f.mean((0, 1)), f.std((0, 1))
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(f.shape[2], 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)
    ).to(dev)
    o = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(1500):
        o.zero_grad()
        (-(t * net((f - m) / sd).squeeze(2).log_softmax(1)).sum(1)).mean().backward()
        o.step()
    return lambda f: net((f - m) / sd).squeeze(2).softmax(1).detach()


def balance(mix, k, gen):
    """The even mix: from a random first device, always add the device that brings the
    group's mix nearest to even. mix [R, N, C]."""
    R, N = mix.shape[:2]
    d = mix - 1 / mix.shape[2]
    pick = torch.randint(N, (R, 1), device=dev, generator=gen)
    at = torch.arange(R, device=dev)
    s = d[at, pick[:, 0]]
    used = torch.zeros(R, N, dtype=torch.bool, device=dev)
    used[at, pick[:, 0]] = True
    for _ in range(k - 1):
        c = ((s[:, None] + d) ** 2).sum(-1).masked_fill(used, torch.inf).argmin(1)
        used[at, c] = True
        s = s + d[at, c]
        pick = torch.cat([pick, c[:, None]], 1)
    return pick


class Fed:
    """R runs side by side. own [R, N, n]; every run has its own split and start."""

    def __init__(
        self,
        D,
        seeds,
        alpha=0.1,
        N=100,
        K=10,
        pool="real",
        order=0,
        size=600,
        own=None,
        starts=None,
    ):
        self.D, self.seeds, self.R, self.N, self.K = D, list(seeds), len(seeds), N, K
        self.gen = torch.Generator(dev).manual_seed(9000 + order)
        uniq = {}
        self.own = (
            torch.stack(
                [
                    uniq[s]
                    if s in uniq
                    else uniq.setdefault(s, D.split(s, alpha, N, size, pool))
                    for s in self.seeds
                ]
            )
            if own is None
            else own
        )
        u0 = {s: start(s) for s in set(self.seeds if starts is None else starts)}
        self.w0 = torch.stack(
            [u0[s] for s in (self.seeds if starts is None else starts)]
        )
        self.w = self.w0.clone()
        self.round = 0
        self.last = torch.full((self.R, N), -1.0, device=dev)
        self.times = torch.zeros(self.R, N, device=dev)
        self.at = torch.arange(self.R, device=dev)

    def contact(self, batches=10):
        """First contact of all devices of all runs: [R, N, C, 12]."""
        own = self.own.reshape(-1, self.own.shape[2])
        w = self.w0.repeat_interleave(self.N, 0)
        return torch.cat(
            [
                last_layer(train(self.D, a, b, self.gen, batches=batches), a)
                for a, b in zip(w.split(500), own.split(500))
            ]
        ).reshape(self.R, self.N, 10, -1)

    def step(self, pick, keep=False):
        """Train the picked devices [R, K] from the global models and average."""
        own = self.own.gather(
            1, pick[..., None].expand(-1, -1, self.own.shape[2])
        ).reshape(-1, self.own.shape[2])
        w = train(
            self.D, self.w.repeat_interleave(pick.shape[1], 0), own, self.gen
        ).reshape(self.R, pick.shape[1], P)
        self.round += 1
        self.last.scatter_(
            1,
            pick,
            torch.as_tensor(self.round, device=dev, dtype=torch.float)
            .expand(pick.shape)
            .contiguous(),
        )
        self.times.scatter_add_(1, pick, torch.ones_like(pick, dtype=torch.float))
        old = self.w
        self.w = w.mean(1)
        return (w, old) if keep else None


def rounds_to(curve, target, stay=3):
    """First round from which the accuracy stays at the target for three rounds; None if
    never."""
    ok = np.asarray(curve) >= target
    return next(
        (i + 1 for i in range(len(ok) - stay + 1) if ok[i : i + stay].all()), None
    )


TARGETS = {"mnist": (95, 97), "fashion": (75, 80)}
ROUNDS = {"mnist": 40, "fashion": 60}


def summary(curves, name):
    c = np.asarray(curves)
    t = [[rounds_to(x, y) for x in c] for y in TARGETS[name]]
    med = lambda v: float(np.median([99 if x is None else x for x in v]))
    say = lambda v: (
        f"{med(v):g} [{min(99 if x is None else x for x in v)}-{max(99 if x is None else x for x in v)}]"
        + (f" never {sum(x is None for x in v)}" if None in v else "")
    )
    return f"mean {c.mean():.2f} (sd {c.mean(1).std():.2f}) to {TARGETS[name][0]}: {say(t[0])}  to {TARGETS[name][1]}: {say(t[1])}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="mnist")
    p.add_argument("--rule", default="random")
    p.add_argument("--seeds", default="200-219")
    p.add_argument("--orders", default="0")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--pool", default="real")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=0)
    a = p.parse_args()
    D = Data(a.data)
    lo, hi = map(int, a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    T = a.rounds or ROUNDS[a.data]
    res = {}
    t0 = time.time()
    for o in map(int, a.orders.split(",")):
        E = Fed(D, seeds, a.alpha, pool=a.pool, order=o)
        choice = torch.Generator(dev).manual_seed(77 + (0 if a.fixed else o))
        if a.rule == "labels":
            mix = torch.stack([D.counts(x) / 600 for x in E.own])
        if a.rule == "est10":
            f = E.contact()
            mix = torch.stack(
                [make_reader(D, E.w0[i], s, E.gen)(f[i]) for i, s in enumerate(seeds)]
            )
            t = torch.stack([D.counts(x) / 600 for x in E.own])
            print(f"reader: error {(mix - t).abs().sum(-1).mean() / 2:.3f}", flush=True)
        cur = []
        for r in range(T):
            E.step(
                torch.rand(E.R, E.N, device=dev, generator=choice).topk(E.K, 1).indices
                if a.rule == "random"
                else balance(mix, E.K, choice)
            )
            cur.append(test_acc(D, E.w))
        res[o] = torch.stack(cur, 1).cpu().numpy().tolist()
        print(
            f"{time.time() - t0:.0f}s {a.data} {a.rule}{' fixed choice' if a.fixed else ''} pool {a.pool} order {o}: {summary(res[o], a.data)} devices used {(E.times > 0).sum(1).float().mean():.0f}",
            flush=True,
        )
        json.dump(dict(args=vars(a), seeds=seeds, curves=res), open(a.out, "w"))
