"""Within one round: how good are the groups of an agent, of the even mix (true labels
and reader), in standard deviations of random groups? All 100 devices train in the
scored states; new simulated splits (seeds 90000+); nothing here is used for learning.
"""

import argparse

from oneround import corr, score
from play import *

p = argparse.ArgumentParser()
p.add_argument("--data", default="mnist")
p.add_argument("--agents", required=True)
p.add_argument("--runs", type=int, default=10)
p.add_argument("--at", default="0,1,2,4,7,11,16,22,30,38")
p.add_argument("--pool", default="learn")
a = p.parse_args()
D = Data(a.data)
at = [int(x) for x in a.at.split(",")]
seeds = list(range(90000, 90000 + a.runs))
E = Fed(D, seeds, pool=a.pool, order=5)
con = E.contact()
gen = torch.Generator(dev).manual_seed(0)
true = torch.stack([D_counts(E, i) for i in range(E.R)])
mix = torch.stack(
    [make_reader(D, E.w0[i], s, E.gen)(con[i]) for i, s in enumerate(seeds)]
)
nets = {n: load(n) for n in a.agents.split(",")}
lead = list(nets)[0]
tot = {}
for r in range(max(at) + 1):
    with torch.no_grad():
        x = features(con, E.w, E.w0, E.last, E.times, E.round, E.K)
        S = {n: net.pick(x, 10, gen) for n, net in nets.items()}
    if r in at:
        S = {
            "random": torch.rand(E.R, 50, 100, device=dev, generator=gen)
            .topk(10, 2)
            .indices,
            "even, true labels": torch.stack(
                [balance(true, 10, gen) for _ in range(10)], 1
            ),
            "even, reader": torch.stack([balance(mix, 10, gen) for _ in range(10)], 1),
            **S,
        }
        W = train(
            D, E.w.repeat_interleave(100, 0), E.own.reshape(-1, 600), E.gen
        ).reshape(E.R, 100, P)
        A = {
            n: torch.stack([score(D, W[i], s[i]) for i in range(E.R)]).mean(-1)
            for n, s in S.items()
        }
        m, sd = A["random"].mean(1, keepdim=True), A["random"].std(1, keepdim=True)
        for n in A:
            tot.setdefault(n, []).append(((A[n] - m) / sd).mean(1))
        print(
            f"round {r + 1}: random {m.mean():.1f} sd {sd.mean():.2f} | "
            + ", ".join(f"{n} {tot[n][-1].mean():+.2f}" for n in A if n != "random"),
            flush=True,
        )
        E.w = torch.stack([W[i][S[lead][i, 0]].mean(0) for i in range(E.R)])
        pick = S[lead][:, 0]
        E.round += 1
        E.last.scatter_(1, pick, float(E.round))
        E.times.scatter_add_(1, pick, torch.ones_like(pick, dtype=torch.float))
    else:
        E.step(S[lead][:, 0])
b = torch.stack(tot["even, reader"]).mean(0)
for n in tot:
    if n != "random":
        v = torch.stack(tot[n]).mean(0)
        lo, hi = boot((v - b).cpu().numpy())
        print(
            f"{n}: all rounds {v.mean():+.2f}; more than the even mix by the reader {(v - b).mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
        )
