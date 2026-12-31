"""Whole runs with an agent or a rule on given splits; test accuracy and accuracy on the
reward images after every round. A method is a rule (random, est10, labels) or
file.safetensors[:greedy|first|temp0.3|shuffle]."""

import argparse
import json
import os
import time
from typing import Any

from agent import *
from fed import *


def balance2(
    mix, k, gen, E, state, own=0.0, past=0.0, rest=0, even=0.0, first="random"
):
    """The even mix with extras (yardsticks, not agents): own: price of a device's own
    unevenness; past: share of the earlier groups' surplus that is carried on; rest: a
    device rests so many rounds; even: price of every earlier training of a device."""
    R, N = mix.shape[:2]
    d = mix - 1 / mix.shape[2]
    at = E.at
    s = state.get("s", torch.zeros_like(d[:, 0])) * past
    carry = s
    used = (E.last >= 0) & (E.round - E.last < rest)
    extra = own * (d**2).sum(-1) + even * E.times
    pick = []
    for j in range(k):
        c = ((s[:, None] + d) ** 2).sum(-1) + extra
        if j == 0 and first == "random":
            c = torch.rand(R, N, device=dev, generator=gen)
        c = c.masked_fill(used, torch.inf).argmin(1)
        used = used.clone()
        used[at, c] = True
        s = s + d[at, c]
        pick.append(c)
    state["s"] = s
    return torch.stack(pick, 1)


def play(E, method, T, choice, cache, con: Any = None, net: Any = None):
    kind, _, use = method.partition(":")
    state = {}
    opts = {
        q.split("=")[0]: (
            q.split("=")[1] if q.split("=")[0] == "first" else float(q.split("=")[1])
        )
        for q in use.split("+")
        if "=" in q
    }
    if kind in ("est10", "labels"):
        if kind not in cache:
            cache[kind] = (
                torch.stack([D_counts(E, i) for i in range(E.R)])
                if kind == "labels"
                else torch.stack(
                    [
                        make_reader(E.D, E.w0[i], s, E.gen)(con[i])
                        for i, s in enumerate(E.seeds)
                    ]
                )
            )
        mix = cache[kind]
    cur, val = [], []
    for r in range(T):
        with torch.no_grad():
            if kind == "random":
                pick = (
                    torch.rand(E.R, E.N, device=dev, generator=choice)
                    .topk(E.K, 1)
                    .indices
                )
            elif kind in ("est10", "labels"):
                pick = (
                    balance2(mix, E.K, choice, E, state, **opts)
                    if opts
                    else balance(mix, E.K, choice)
                )
            else:
                x = features(con, E.w, E.w0, E.last, E.times, E.round, E.K)
                temp = float(use[4:]) if use.startswith("temp") else 0.0
                if use == "shuffle":
                    x = torch.cat(
                        [con_x(x, r, choice)], -1
                    )  # leak check: every device gets the first contact of another one
                pick = net.pick(
                    x,
                    E.K,
                    choice,
                    first="random" if use == "first" else "greedy",
                    temp=temp,
                )[:, 0]
        E.step(pick)
        cur.append(test_acc(E.D, E.w))
        val.append(hits(E.w, E.D.X[E.D.reward], E.D.Y[E.D.reward]).sum(1) / 20)
    return torch.stack(cur, 1).cpu().numpy(), torch.stack(val, 1).cpu().numpy()


_perm = {}


def con_x(x, r, gen):
    """Exchange the first contacts between the devices of a run, the same way in every
    round."""
    if r == 0:
        _perm["p"] = torch.rand(x.shape[:2], device=dev, generator=gen).argsort(1)
    return torch.cat(
        [
            x.gather(1, _perm["p"][..., None, None].expand(*x.shape[:3], 12)),
            x[..., 12:],
        ],
        -1,
    )


def D_counts(E, i):
    return E.D.counts(E.own[i]) / 600


def boot(d, n=10000):
    d = np.asarray(d)
    q = np.random.default_rng(0)
    m = d[q.integers(len(d), size=(n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def compare(A, B, name):
    """Paired comparison of two methods; A, B: [choices, splits, rounds]. Positive
    accuracy and negative rounds are good for A."""
    A, B = np.asarray(A), np.asarray(B)
    T = A.shape[2]
    d = A.mean((0, 2)) - B.mean((0, 2))
    lo, hi = boot(d)
    out = [f"mean accuracy {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"]
    for t in TARGETS[name]:
        f = lambda X: np.array([[rounds_to(c, t) or T + 1 for c in x] for x in X]).mean(
            0
        )
        a, b = f(A), f(B)
        r = (a - b) / b * 100
        l, h = boot(r)
        out.append(
            f"to {t}: median {np.median(a):g} against {np.median(b):g} ({(np.median(a) / np.median(b) - 1) * 100:+.0f}%), paired median {np.median(r):+.0f}%, mean {r.mean():+.0f}% [{l:+.0f}, {h:+.0f}]"
        )
    return "; ".join(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="mnist")
    p.add_argument("--methods", required=True)
    p.add_argument("--seeds", default="200-219")
    p.add_argument("--orders", default="0")
    p.add_argument("--pool", default="real")
    p.add_argument("--alpha", default="0.1")
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--devices", type=int, default=100)
    p.add_argument("--k", type=int, default=10)
    a = p.parse_args()
    D = Data(a.data)
    lo, hi = map(int, a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    T = a.rounds or ROUNDS[a.data]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    t0 = time.time()
    for o in map(int, a.orders.split(",")):
        con, cache = None, {}
        for m in a.methods.split(","):
            if str(o) in res.get(m, {}):
                continue
            E = Fed(
                D,
                seeds,
                a.alpha if a.alpha.startswith("share") else float(a.alpha),
                a.devices,
                a.k,
                pool=a.pool,
                order=o,
            )
            choice = torch.Generator(dev).manual_seed(77 + o)
            if not m.startswith(("random", "labels")) and con is None:
                con = E.contact()
            net = None
            if ".safetensors" in m:
                net = load(m.split(":")[0])
            c, v = play(E, m, T, choice, cache, con, net)
            res.setdefault(m, {})[str(o)] = dict(test=c.tolist(), val=v.tolist())
            again = (E.times.sum(1) ** 2 / (E.times**2).sum(1)).mean().item()
            res[m][str(o)]["used"] = used = (E.times > 0).sum(1).float().mean().item()
            print(
                f"{time.time() - t0:4.0f}s {a.data} {m} order {o}: reward images {v.mean():.2f} | test {summary(c, a.data)} | devices used {used:.0f}, as if equally often {again:.0f}",
                flush=True,
            )
            json.dump(res, open(a.out, "w"))
    if "random" in res:
        R = [x["test"] for x in res["random"].values()]
        for m in res:
            if m != "random":
                print(
                    f"{m} against random: {compare([x['test'] for x in res[m].values()], R, a.data)}"
                )
