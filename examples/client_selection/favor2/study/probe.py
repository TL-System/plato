"""How much can ANY choice of 10 of 100 devices gain in the Favor setup? Study code, not
used by Plato.

All 100 devices train at once on the graphics card (vmap), so that many choices can be
compared from the same global model. Same model, split, SGD (0.01, 0.5), 5 epochs, batch
10 as the example."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, grad, vmap

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--src", default=str(HERE.parents[1] / "favor"))
p.add_argument("--mnist", default=str(HERE.parents[3] / "runtime/data/MNIST/raw"))
p.add_argument("--share", type=float, default=0.8)
p.add_argument("--policies", default="random,balanced,fixed,all,oracle")
p.add_argument("--seeds", default="1,2,3")
p.add_argument("--rounds", type=int, default=30)
p.add_argument("--subsets", type=int, default=200)
p.add_argument("--probe", default="")
p.add_argument("--out", default="probe.json")
p.add_argument("--iid", action="store_true")
p.add_argument("--model", default="favor")
p.add_argument("--bad", type=float, default=0)
p.add_argument("--wrong", type=float, default=0.8)
p.add_argument("--sweeps", type=int, default=1)
p.add_argument("--alpha", type=float, default=0)
a = p.parse_args()
sys.path.insert(0, a.src)
from favor_data import build_client_partitions
from favor_model import Model

if a.model == "lenet5":
    sys.path.insert(0, str(Path(a.src).resolve().parents[2]))
    from plato.models.lenet5 import Model
import random

from favor_selection_strategy import kcenter_clusters

dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def idx(name):
    b = (Path(a.mnist) / name).read_bytes()
    nd = b[3]
    dims = [int.from_bytes(b[4 + 4 * i : 8 + 4 * i], "big") for i in range(nd)]
    return torch.from_numpy(
        np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims).copy()
    )


norm = lambda x: ((x.float() / 255 - 0.1307) / 0.3081).unsqueeze(1).to(dev)
X, Y = (
    norm(idx("train-images-idx3-ubyte")),
    idx("train-labels-idx1-ubyte").long().to(dev),
)
Xt, Yt = (
    norm(idx("t10k-images-idx3-ubyte")),
    idx("t10k-labels-idx1-ubyte").long().to(dev),
)
if a.iid:
    perm = np.random.default_rng(1).permutation(60000)
    part = torch.tensor(perm.reshape(100, 600), device=dev)
else:
    parts = build_client_partitions(
        Y.cpu().numpy(), 100, 600, 1, dominant_share=a.share
    )
    part = torch.tensor([parts[i + 1] for i in range(100)], device=dev)


def dirichlet(seed):
    q = np.random.default_rng(1000 + seed)
    y = Y.cpu().numpy()
    own = []
    for _ in range(100):
        w = q.dirichlet(np.repeat(a.alpha, 10))[y] + 1e-12
        own.append(q.choice(60000, 600, replace=False, p=w / w.sum()))
    return torch.tensor(np.array(own), device=dev)


def counts():
    return (
        torch.stack(
            [torch.bincount(Y[part[i]], minlength=10) for i in range(100)]
        ).double()
        / 600
    )


main = (
    torch.stack([torch.bincount(Y[part[i]], minlength=10).argmax() for i in range(100)])
    .cpu()
    .numpy()
)
base = Model().to(dev)
BAD = np.zeros(100, bool)
LAB = Y[part]


def loss(params, x, y):
    return torch.nn.functional.cross_entropy(functional_call(base, params, (x,)), y)


vgrad = vmap(grad(loss))


def train(glob, ids, gen, data=None, steps=None):
    """Return the weights of the devices `ids` after 5 local epochs from `glob`."""
    n = len(ids)
    w = {k: v.unsqueeze(0).repeat(n, *[1] * v.dim()) for k, v in glob.items()}
    m = {k: torch.zeros_like(v) for k, v in w.items()}
    t = torch.as_tensor(ids, device=dev)
    own = (part if data is None else data)[t]
    lab = LAB[t] if data is None and a.bad else Y[own]
    for _ in range(5 if steps is None else 1):
        order = torch.argsort(torch.rand(n, 600, device=dev, generator=gen), 1)
        rows = own.gather(1, order)
        for s in range(0, 600 if steps is None else steps * 10, 10):
            r = rows[:, s : s + 10]
            g = vgrad(w, X[r], lab.gather(1, order[:, s : s + 10]))
            for k in w:
                m[k].mul_(0.5).add_(g[k])
                w[k].sub_(m[k], alpha=0.01)
    return w


@torch.no_grad()
def accs(stack):
    """Test accuracy of every model in the stack."""
    n = next(iter(stack.values())).shape[0]
    hit = torch.zeros(n, device=dev)
    f = vmap(lambda q, x: functional_call(base, q, (x,)), in_dims=(0, None))
    for s in range(0, 10000, 1000):
        for j in range(0, n, 25):
            hit[j : j + 25] += (
                f(
                    {k: v[j : j + 25] for k, v in stack.items()}, Xt[s : s + 1000]
                ).argmax(-1)
                == Yt[s : s + 1000]
            ).sum(1)
    return (hit / 100).cpu().numpy()


def mix(w, sets):
    """Average the devices of each row of `sets` (positions in the stack)."""
    t = torch.as_tensor(np.asarray(sets), device=dev)
    return {
        k: v[t.reshape(-1)].reshape(*t.shape, *v.shape[1:]).mean(1)
        for k, v in w.items()
    }


def rate(w, sets):
    """Test accuracy after averaging each row of `sets`, 25 rows at a time."""
    return np.concatenate(
        [accs(mix(w, sets[i : i + 25])) for i in range(0, len(sets), 25)]
    )


def held(seed):
    """5,000 training images that no device has: the validation set of the server."""
    free = np.setdiff1d(np.arange(60000), part.cpu().numpy())
    v = torch.as_tensor(
        np.random.default_rng(seed).choice(free, 2000, replace=False), device=dev
    )
    return X[v], Y[v]


@torch.no_grad()
def score(w, sets, V, by):
    """Validation accuracy, or minus the validation loss, of the average of each row of
    `sets`."""
    out = []
    f = vmap(lambda q, x: functional_call(base, q, (x,)), in_dims=(0, None))
    for i in range(0, len(sets), 25):
        q = mix(w, sets[i : i + 25])
        n = len(sets[i : i + 25])
        t = torch.zeros(n, device=dev)
        for s in range(0, len(V[1]), 1000):
            z = f(q, V[0][s : s + 1000])
            y = V[1][s : s + 1000]
            t += (
                (z.argmax(-1) == y).sum(1)
                if by == "acc"
                else z.log_softmax(-1)[:, torch.arange(len(y)), y].sum(1)
            )
        out.append(t / len(V[1]))
    return torch.cat(out).cpu().numpy()


def search(w, V, by, rng, sweeps=a.sweeps):
    """Best of 100 random groups, then each of the ten places takes the device that
    helps most, twice."""
    sets = np.array([rng.choice(100, 10, replace=False) for _ in range(100)])
    v = score(w, sets, V, by)
    best = sets[v.argmax()].copy()
    top = v.max()
    evals = 100
    for _ in range(sweeps):
        old = best.copy()
        for p in range(10):
            c = np.setdiff1d(np.arange(100), best)
            t = np.repeat(best[None], len(c), 0)
            t[:, p] = c
            v = score(w, t, V, by)
            if v.max() > top:
                top = v.max()
                best = t[v.argmax()].copy()
        if (old == best).all():
            break
    return best


def last(w, g):
    """Per device and class: change of the bias, of the mean weight and of the norm of
    the class's row in the last layer."""
    (kw, kb) = [k for k in g][-2:]
    dw, db = w[kw] - g[kw], w[kb] - g[kb]
    assert dw.shape[1] == 10 and db.shape[1:] == (10,)
    f = torch.stack(
        [db, dw.mean(2), dw.norm(dim=2), (w[kw].norm(dim=2) - g[kw].norm(dim=1))], 2
    ).double()
    return torch.cat(
        [
            f,
            f - f.mean(1, keepdim=True),
            f / f.abs().amax(1, keepdim=True).clamp_min(1e-9),
        ],
        2,
    )


def estimate(w, g, seed, gen, steps=None):
    """Estimate the label mix of every device from its weights. The server learns the
    rule on 300 devices that it simulates with its own 5,000 images."""
    free = np.setdiff1d(np.arange(60000), part.cpu().numpy())
    q = np.random.default_rng(500 + seed)
    v = q.choice(free, 5000, replace=False)
    y = Y.cpu().numpy()[v]
    F, T = [], []
    for _ in range(3):
        own = np.array(
            [
                q.choice(
                    v,
                    600,
                    p=(lambda z: z / z.sum())(
                        q.dirichlet(np.repeat(np.exp(q.uniform(np.log(0.05), 0)), 10))[
                            y
                        ]
                        + 1e-12
                    ),
                )
                for _ in range(100)
            ]
        )
        own = torch.tensor(own, device=dev)
        F.append(last(train(g, range(100), gen, own, steps), g))
        T.append(
            torch.stack([torch.bincount(Y[o], minlength=10) for o in own]).double()
            / 600
        )
    F, T = torch.cat(F), torch.cat(T)
    net = (
        torch.nn.Sequential(
            torch.nn.Linear(F.shape[2], 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)
        )
        .to(dev)
        .double()
    )
    m, sd = F.mean((0, 1)), F.std((0, 1))
    o = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(1500):
        o.zero_grad()
        (-(T * net((F - m) / sd).squeeze(2).log_softmax(1)).sum(1)).mean().backward()
        o.step()
    with torch.no_grad():
        e = net((last(w, g) - m) / sd).squeeze(2).softmax(1)
    t = counts()
    print(
        f"estimated label mix: mean error {(e - t).abs().sum(1).mean() / 2:.3f} (always even: {(t - 0.1).abs().sum(1).mean() / 2:.3f}), r {np.corrcoef(e.cpu().numpy().ravel(), t.cpu().numpy().ravel())[0, 1]:.3f}",
        flush=True,
    )
    return e


def offline(g, seed, gen, points=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32)):
    """Before the run: the server simulates a training with its own 5,000 images and
    learns to read label mixes at every stage of it."""
    free = np.setdiff1d(np.arange(60000), part.cpu().numpy())
    q = np.random.default_rng(500 + seed)
    v = q.choice(free, 5000, replace=False)
    y = Y.cpu().numpy()[v]
    F, T = [], []

    def sim(n):
        return torch.tensor(
            np.array(
                [
                    q.choice(
                        v,
                        600,
                        p=(lambda z: z / z.sum())(
                            q.dirichlet(
                                np.repeat(np.exp(q.uniform(np.log(0.05), 0)), 10)
                            )[y]
                            + 1e-12
                        ),
                    )
                    for _ in range(n)
                ]
            ),
            device=dev,
        )

    for r in range(1, max(points) + 1):
        n = 100 if r in points else 10
        own = sim(n)
        w = train(g, range(n), gen, own)
        if n == 100:
            F.append(last(w, g))
            T.append(
                torch.stack([torch.bincount(Y[o], minlength=10) for o in own]).double()
                / 600
            )
        g = {k: x[0] for k, x in mix(w, [range(10)]).items()}
    F, T = torch.cat(F), torch.cat(T)
    net = (
        torch.nn.Sequential(
            torch.nn.Linear(F.shape[2], 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )
        .to(dev)
        .double()
    )
    m, sd = F.mean((0, 1)), F.std((0, 1))
    o = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
    for _ in range(3000):
        b = torch.randint(len(F), (256,), device=dev)
        o.zero_grad()
        (
            -(T[b] * net((F[b] - m) / sd).squeeze(2).log_softmax(1)).sum(1)
        ).mean().backward()
        o.step()

    def read(w, g):
        with torch.no_grad():
            return net((last(w, g) - m) / sd).squeeze(2).softmax(1)

    return read


@torch.no_grad()
def view(w, g, V):
    """What the server sees when it runs a returned model on its own images: per device
    and class, how the predictions, the loss and the accuracy moved from the sent model.
    """
    f = vmap(lambda q, x: functional_call(base, q, (x,)), in_dims=(0, None))
    hot = torch.nn.functional.one_hot(V[1], 10).float()
    per = hot.sum(0)

    def look(q):
        z = f(q, V[0])
        lp = z.log_softmax(-1)
        own = lp[:, torch.arange(len(V[1])), V[1]]
        return torch.stack(
            [
                lp.exp().mean(1).clamp_min(1e-6).log(),
                -(own @ hot) / per,
                ((z.argmax(-1) == V[1]).float() @ hot) / per,
                torch.nn.functional.one_hot(z.argmax(-1), 10).float().mean(1),
            ],
            2,
        )

    n = next(iter(w.values())).shape[0]
    a_ = torch.cat(
        [look({k: v[i : i + 20] for k, v in w.items()}) for i in range(0, n, 20)]
    )
    b_ = look({k: v[None] for k, v in g.items()})
    d = a_ - b_
    return torch.cat([d, d - d.mean(1, keepdim=True), b_.expand_as(a_), a_], 2).double()


def offline2(g, seed, gen, points=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32)):
    """As `offline`, but by `view`: 3,000 server images make the simulated devices,
    2,000 others are only looked at."""
    free = np.setdiff1d(np.arange(60000), part.cpu().numpy())
    q = np.random.default_rng(500 + seed)
    v = q.choice(free, 5000, replace=False)
    u = torch.as_tensor(v[3000:], device=dev)
    V = (X[u], Y[u])
    v = v[:3000]
    y = Y.cpu().numpy()[v]
    F, T = [], []

    def sim(n):
        return torch.tensor(
            np.array(
                [
                    q.choice(
                        v,
                        600,
                        p=(lambda z: z / z.sum())(
                            q.dirichlet(
                                np.repeat(np.exp(q.uniform(np.log(0.05), 0)), 10)
                            )[y]
                            + 1e-12
                        ),
                    )
                    for _ in range(n)
                ]
            ),
            device=dev,
        )

    for r in range(1, max(points) + 1):
        n = 100 if r in points else 10
        own = sim(n)
        w = train(g, range(n), gen, own)
        if n == 100:
            F.append(view(w, g, V))
            T.append(
                torch.stack([torch.bincount(Y[o], minlength=10) for o in own]).double()
                / 600
            )
        g = {k: x[0] for k, x in mix(w, [range(10)]).items()}
    F, T = torch.cat(F), torch.cat(T)
    net = (
        torch.nn.Sequential(
            torch.nn.Linear(F.shape[2], 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )
        .to(dev)
        .double()
    )
    m, sd = F.mean((0, 1)), F.std((0, 1)) + 1e-6
    o = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-4)
    for _ in range(3000):
        b = torch.randint(len(F), (256,), device=dev)
        o.zero_grad()
        (
            -(T[b] * net((F[b] - m) / sd).squeeze(2).log_softmax(1)).sum(1)
        ).mean().backward()
        o.step()

    def read(w, g):
        with torch.no_grad():
            return net(((view(w, g, V) - m) / sd).clamp(-6, 6)).squeeze(2).softmax(1)

    return read


def spoil(seed):
    """A share of the devices has wrong labels: `wrong` of their images get a random
    one. The test, server and simulated images stay right."""
    global LAB, BAD
    q = torch.Generator(dev).manual_seed(7000 + seed)
    LAB = Y[part].clone()
    BAD = np.zeros(100, bool)
    BAD[
        np.random.default_rng(7000 + seed).choice(100, int(100 * a.bad), replace=False)
    ] = True
    hit = (torch.rand(LAB.shape, device=dev, generator=q) < a.wrong) & torch.as_tensor(
        BAD, device=dev
    )[:, None]
    LAB[hit] = torch.randint(10, (int(hit.sum()),), device=dev, generator=q)


def balanced(rng):
    return [int(rng.choice(np.flatnonzero(main == d))) for d in range(10)]


def start(seed):
    torch.manual_seed(seed)
    return {k: v.detach().to(dev).clone() for k, v in Model().state_dict().items()}


out = {"share": a.share, "iid": a.iid, "curves": {}, "probe": []}
t0 = time.time()
want = {int(x) for x in a.probe.split(",") if x}
for seed in [int(x) for x in a.seeds.split(",")]:
    if a.alpha:
        part = dirichlet(seed)
        main = counts().argmax(1).cpu().numpy()
    if a.bad:
        spoil(seed)
    for pol in a.policies.split(","):
        rng = np.random.default_rng(seed)
        gen = torch.Generator(dev).manual_seed(seed)
        g = start(seed)
        curve = []
        used = set()
        wrong = []
        same = balanced(np.random.default_rng(seed + 100))
        if (
            pol == "kcenter"
        ):  # groups by the weights after one first pass of all devices; no labels
            w = train(g, range(100), gen)
            flat = {
                i: torch.cat([v[i].reshape(-1) for v in w.values()]).cpu()
                for i in range(100)
            }
            groups = kcenter_clusters(flat, 10, random.Random(seed))
            print(
                "groups",
                [len(x) for x in groups],
                "digits per group",
                [len(set(main[x])) for x in groups],
                flush=True,
            )
        if (
            pol == "match" or pol.startswith(("est", "labels")) or want
        ):  # mean matching: by the weights after the first pass, or by the true labels
            if pol.startswith("labels"):
                prof = counts()
                goal = torch.full((10,), 0.1, device=dev, dtype=torch.double)
            elif pol.startswith("est"):
                n = int(pol[3:]) if pol[3:] else None
                prof = estimate(
                    train(g, range(100), gen, None, n), g, seed, gen, n
                )  # estN: a first contact of N batches
            if pol.startswith("est"):
                goal = torch.full((10,), 0.1, device=dev, dtype=torch.double)
            elif not pol.startswith("labels"):
                w = train(g, range(100), gen)
                prof = torch.cat(
                    [(v - g[k]).reshape(100, -1) for k, v in w.items()], 1
                ).double()
                goal = prof.mean(0)
            K = ((prof - goal) @ (prof - goal).T).cpu().numpy()

            def follow():  # more of the classes that the global model is weak at now
                global K
                V = held(seed)
                z = functional_call(base, g, (V[0],)).log_softmax(-1).detach()
                hot = torch.nn.functional.one_hot(V[1], 10).float()
                l = (
                    -(z[torch.arange(len(V[1])), V[1]] @ hot) / hot.sum(0)
                ).double().clamp_min(1e-3) ** (int(pol[7:]) / 10)
                h = l / l.sum()
                D = prof - h
                K = (D @ D.T).cpu().numpy()
                return match()

            def match():
                s = (
                    [int(rng.choice(np.flatnonzero(~BAD)))]
                    if pol.endswith("good")
                    else [int(rng.integers(100))]
                )
                while (
                    len(s) < 10
                ):  # add the device that brings the group's mean nearest to the goal
                    c = K[s].sum(0) * 2 + np.diag(K)
                    c[s] = np.inf
                    c[BAD & pol.endswith("good")] = np.inf
                    s.append(int(c.argmin()))
                return s

        if pol.startswith(
            "online"
        ):  # no first pass: a device is known only after it has trained
            new = int(pol[7:] or 0) if pol[6:7] == "v" else 0
            read = (offline2 if pol[6:7] == "v" else offline)(g, seed, gen)
            know = torch.full((100, 10), 0.1, device=dev, dtype=torch.double)
            seen = np.zeros(100, bool)
            err = []

            def group():
                D = know - 0.1
                K = (D @ D.T).cpu().numpy()
                if not seen.any():
                    return rng.choice(100, 10, replace=False).tolist()
                K[~seen, ~seen] = np.diag(K)[
                    seen
                ].mean()  # what an unknown device adds on average
                u = np.flatnonzero(~seen)
                s = (
                    rng.choice(u, min(new, len(u)), replace=False).tolist()
                    if new and len(u)
                    else [int(rng.integers(100))]
                )  # onlinevN: at least N devices that are still unknown
                while len(s) < 10:
                    c = K[s].sum(0) * 2 + np.diag(K) + rng.random(100) * 1e-6
                    c[s] = np.inf
                    s.append(int(c.argmin()))
                return s

        for r in range(1, a.rounds + 1):
            if pol.startswith("online"):
                ids = group()
                w = train(g, ids, gen)
                e = read(w, g)
                t = counts()[ids]
                err.append(float((e - t).abs().sum(1).mean() / 2))
                for n, i in enumerate(ids):
                    know[i] = e[n] if not seen[i] else 0.5 * (know[i] + e[n])
                    seen[i] = True
                g = {k: v.mean(0) for k, v in w.items()}
            elif pol in ("oracle", "all", "search", "searchl") or (
                pol == "random" and r in want
            ):
                w = train(g, range(100), gen)
                rand = np.array(
                    [rng.choice(100, 10, replace=False) for _ in range(a.subsets)]
                )
                if pol == "random":
                    sc = rate(w, rand)
                    bal = np.array([balanced(rng) for _ in range(a.subsets // 2)])
                    sb = rate(w, bal)
                    sm = rate(w, np.array([match() for _ in range(50)]))
                    twice = [
                        accs(mix(train(g, rand[0], gen), [range(10)]))[0]
                        for _ in range(6)
                    ]
                    D = np.zeros((a.subsets, 100))
                    D[np.arange(a.subsets)[:, None], rand] = 1
                    dig = np.array([len(set(main[x])) for x in rand])
                    C = np.array([np.bincount(main[x], minlength=10) for x in rand])
                    out["probe"].append(
                        dict(
                            seed=seed,
                            round=r,
                            mean=float(sc.mean()),
                            sd=float(sc.std()),
                            best=float(sc.max()),
                            worst=float(sc.min()),
                            balanced_mean=float(sb.mean()),
                            balanced_sd=float(sb.std()),
                            match_mean=float(sm.mean()),
                            match_best=float(sm.max()),
                            rerun_sd=float(np.std(twice, ddof=1)),
                            all100=float(accs(mix(w, [range(100)]))[0]),
                            single=accs(w).tolist(),
                            corr_digits=float(np.corrcoef(dig, sc)[0, 1]),
                            sets=rand.tolist(),
                            scores=sc.tolist(),
                        )
                    )
                    g = {k: v[0] for k, v in mix(w, rand[:1]).items()}
                elif pol.startswith("search"):
                    ids = search(
                        w, held(seed), "acc" if pol == "search" else "loss", rng
                    )
                    used.update(ids.tolist())
                    g = {k: v[0] for k, v in mix(w, ids[None]).items()}
                elif pol == "all":
                    g = {k: v.mean(0) for k, v in w.items()}
                else:
                    sc = rate(w, rand)
                    g = {k: v[0] for k, v in mix(w, rand[sc.argmax()][None]).items()}
            else:
                ids = {
                    "random": lambda: rng.choice(100, 10, replace=False).tolist(),
                    "balanced": lambda: balanced(rng),
                    "fixed": lambda: same,
                    "match": lambda: match(),
                    "labels": lambda: match(),
                    "labelsgood": lambda: match(),
                    **(
                        {
                            p: follow
                            for p in a.policies.split(",")
                            if p.startswith("labelsh")
                        }
                        if pol.startswith("labelsh")
                        else {}
                    ),
                    **{
                        p: (lambda: match())
                        for p in a.policies.split(",")
                        if p.startswith("est")
                    },
                    "kcenter": lambda: [int(rng.choice(x)) for x in groups],
                }[pol]()
                g = {k: v.mean(0) for k, v in train(g, ids, gen).items()}
            if pol not in ("oracle", "all", "random", "search", "searchl"):
                used.update(ids)
            if a.bad and pol not in ("oracle", "all"):
                wrong.append(float(BAD[np.asarray(ids)].mean()))
            curve.append(float(accs({k: v[None] for k, v in g.items()})[0]))
        if pol.startswith("online"):
            print(
                "error of the estimates by round",
                [round(x, 2) for x in err[::4]],
                "devices known",
                int(seen.sum()),
                flush=True,
            )
        out["curves"].setdefault(pol, {})[seed] = curve
        hit = lambda t: next((i + 1 for i, x in enumerate(curve) if x >= t), None)
        print(
            f"{time.time() - t0:5.0f}s alpha {a.alpha} share {'iid' if a.iid else a.share} {pol:10s} seed {seed}: 70/80/90/95/97/98% at {hit(70)}/{hit(80)}/{hit(90)}/{hit(95)}/{hit(97)}/{hit(98)}  last {curve[-1]:.2f} devices {len(used)}"
            + (
                f" picks with wrong labels {np.mean(wrong) * 100:.0f}%" if wrong else ""
            ),
            flush=True,
        )
json.dump(out, open(a.out, "w"))
for q in out["probe"]:
    print(
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in q.items()
            if k not in ("sets", "scores", "single")
        }
    )
