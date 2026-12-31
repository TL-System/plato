"""Exploration factor of Oort against random and the shipped agent of Favor 2.

Runs in the simulator of the Favor 2 example, with Oort's own selection code, on 20 ways
of dividing MNIST. The devices are equally fast, so only the loss and the exploration
decide."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
import torchvision

FAVOR2 = Path(__file__).resolve().parents[1]
REPO = FAVOR2.parents[2]
sys.path[:0] = [str(FAVOR2), str(FAVOR2.parent / "oort")]
p = argparse.ArgumentParser()
p.add_argument("--splits", default="400-419")
p.add_argument("--rounds", type=int, default=40)
p.add_argument("--data", default=str(REPO / "runtime/data"))
p.add_argument("--out", required=True)
args = p.parse_args()
sys.argv = [sys.argv[0], "-c", str(FAVOR2 / "favor2_MNIST_lenet5.toml")]
sys.argv += ["-b", str(REPO / "runtime/favor2-oort")]
from plato.config import Config

Config()
from favor2_agent import *
from favor2_simulator import *
from oort_selection_strategy import OortSelectionStrategy
from safetensors.torch import load_file

from plato.models.lenet5 import Model

dev = "cuda"
T = args.rounds
N, K = 100, 10
D = args.data
tr = torchvision.datasets.MNIST(D, train=True)
te = torchvision.datasets.MNIST(D, train=False)
perm = np.random.default_rng(0).permutation(60000)[10000:]
nz = lambda x: ((x.float() / 255 - 0.1307) / 0.3081)[:, None]
X = torch.cat([nz(tr.data[perm]), nz(te.data)]).to(dev)
Y = torch.cat([tr.targets[perm], te.targets]).to(dev)


def make():
    s = Simulator(Model, X, Y, Settings())
    s.pool_size = 50000
    s.classes = 10
    return s


sim = make()
lo, hi = map(int, args.splits.split("-"))
seeds = list(range(lo, hi + 1))
own = torch.stack([sim.split(s) for s in seeds])
R = len(seeds)
rows = torch.arange(R, device=dev)[:, None]
_ce = nn.functional.cross_entropy


class Tap:  # sum of squared losses of the images, per model, as OortLossStrategy
    on = False
    acc = []
    B = 0


def ce(o, y, reduction="mean", **k):
    if Tap.on and reduction == "sum":
        with torch.no_grad():
            Tap.acc.append(
                (Tap.B, (_ce(o, y, reduction="none") ** 2).view(-1, 10).sum(1))
            )
    return _ce(o, y, reduction=reduction, **k)


setattr(nn.functional, "cross_entropy", ce)


def run(name, oort=None):
    g = torch.Generator(dev).manual_seed(77)
    model = sim.start(seeds)
    start = sim.last_layer(model)
    last = torch.full((R, N), -1.0, device=dev)
    cnt = torch.zeros_like(last)
    cur = []
    rng = [random.Random(s) for s in seeds]
    if name == "favor2":
        a = Agent().to(dev)
        a.load_state_dict(load_file(FAVOR2 / "mnist-agent.safetensors"))
        con = normalize_contact(
            layer_features(
                sim.last_layer(sim.train(model, own, g, contact=True)),
                start[:, None],
                10,
            )
        )
    if oort is not None:
        st = [OortSelectionStrategy() for _ in seeds]
        cx = [NS(total_clients=N, current_round=0, rng=r, server=None) for r in rng]
        for s, c in zip(st, cx):
            s.setup(c)
            s.exploration_factor = oort
        for s in st:
            s.decay = None
    for t in range(T):
        if oort is not None:
            for c in cx:
                c.current_round = t + 1
            if name == "oort-paper":
                for s in st:
                    s.exploration_factor = max(0.2, 0.9 * 0.98**t)
            pick = (
                torch.tensor(
                    [
                        s.select_clients(list(range(1, N + 1)), K, c)
                        for s, c in zip(st, cx)
                    ],
                    device=dev,
                )
                - 1
            )
        elif name == "favor2":
            pick = a.pick(
                features(con, sim.last_layer(model), start, last, cnt, t, K), K
            )[:, 0]
        else:
            pick = torch.tensor([r.sample(range(N), K) for r in rng], device=dev)
        Tap.on = oort is not None
        Tap.acc = []
        Tap.B = 0
        w = sim.train(model, own[rows, pick], g)
        if oort is not None:
            steps = 300
            v = [x for _, x in Tap.acc]
            q = (
                torch.cat(
                    [
                        torch.stack(v[i : i + steps]).sum(0)
                        for i in range(0, len(v), steps)
                    ]
                )
                .view(R, K)
                .cpu()
                .numpy()
            )
            for i, s in enumerate(st):
                s.on_reports_received(
                    [
                        NS(
                            client_id=int(pick[i, j]) + 1,
                            report=NS(
                                statistical_utility=600 * np.sqrt(q[i, j] / 600),
                                training_time=1.0,
                            ),
                        )
                        for j in range(K)
                    ],
                    cx[i],
                )
        Tap.on = False
        cur.append(sim.accuracy(w, torch.arange(K, device=dev).expand(R, 1, K))[:, 0])
        model = average(w)
        last[rows, pick] = t + 1.0
        cnt[rows, pick] += 1
    c = torch.stack(cur, 1).cpu().numpy()
    f = lambda y, stay=3: float(
        np.median(
            [
                next(
                    (
                        i + 1
                        for i in range(T - stay + 1)
                        if (x[i : i + stay] >= y).all()
                    ),
                    41,
                )
                for x in c
            ]
        )
    )
    print(
        f"{name:12s} mean 1-40 {c.mean():.2f} (sd of splits {c.mean(1).std():.2f}) to95 held {f(95):g} to97 held {f(97):g} first97 {f(97, 1):g} | rounds 1,3,5,10,20,40 {c[:, [i for i in (0, 2, 4, 9, 19, 39) if i < T]].mean(0).round(1).tolist()} used {(cnt > 0).sum(1).float().mean():.0f} at10 mem {torch.cuda.max_memory_allocated() / 2**20:.0f}MB",
        flush=True,
    )
    return c


o = {}
for n, e in (
    ("random", None),
    ("favor2", None),
    ("oort-0.3", 0.3),
    ("oort-0.9", 0.9),
    ("oort-paper", 0.9),
):
    t = time.time()
    o[n] = run(n, e).tolist()
    print(f"{time.time() - t:.0f}s", flush=True)
json.dump(o, open(args.out, "w"))
a = np.array(o["oort-0.9"]).mean(1) - np.array(o["oort-0.3"]).mean(1)
print(
    "oort 0.9 minus 0.3 per split",
    a.round(2).tolist(),
    "mean",
    a.mean().round(2),
    "se",
    (a.std(ddof=1) / np.sqrt(len(a))).round(2),
)
