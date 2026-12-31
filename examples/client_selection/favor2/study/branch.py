"""What of a choice lasts? From one state many groups are tried; afterwards all branches
train the SAME devices with the same batches, so what differs h rounds later comes from
the first group alone. True labels are used here only to describe the groups."""

import argparse
import json

from play import *

p = argparse.ArgumentParser()
p.add_argument("--data", default="mnist")
p.add_argument("--agent", required=True)
p.add_argument("--runs", type=int, default=4)
p.add_argument("--at", default="2,7,14,24")
p.add_argument("--ahead", type=int, default=8)
p.add_argument("--out", required=True)
a = p.parse_args()
D = Data(a.data)
gen = torch.Generator(dev).manual_seed(0)
net: Net = load(a.agent)
res = []
t0 = time.time()
G = 30
for t in map(int, a.at.split(",")):
    seeds = [91000 + 100 * t + i for i in range(a.runs)]
    E = Fed(D, seeds, pool="learn", order=t)
    con = E.contact()
    true = torch.stack([D_counts(E, i) for i in range(E.R)])
    pick = lambda E: net.pick(
        features(con, E.w, E.w0, E.last, E.times, E.round, 10), 10, gen
    )[:, 0]
    with torch.no_grad():
        for _ in range(t):
            E.step(pick(E))
        x = features(con, E.w, E.w0, E.last, E.times, E.round, 10)
        S = torch.cat(
            [
                torch.rand(E.R, 14, 100, device=dev, generator=gen).topk(10, 2).indices,
                net.pick(x, 10, gen, groups=8, temp=0.05),
                torch.stack([balance(true, 10, gen) for _ in range(8)], 1),
            ],
            1,
        )  # [R, G, 10]
        B = Fed.__new__(Fed)
        r = lambda v: v.repeat_interleave(G, 0)
        B.D, B.N, B.K, B.R, B.gen, B.at, B.own, B.w, B.w0, B.last, B.times, B.round = (
            D,
            100,
            10,
            E.R * G,
            E.gen,
            torch.arange(E.R * G, device=dev),
            r(E.own),
            r(E.w),
            r(E.w0),
            r(E.last),
            r(E.times),
            E.round,
        )
        A = []
        for h in range(a.ahead):
            g = S.flatten(0, 1) if h == 0 else r(pick(E))
            order = [
                torch.rand(E.R, 10, 600, device=dev, generator=gen).argsort(2)
                for _ in range(5)
            ]
            own = B.own.gather(1, g[..., None].expand(-1, -1, 600)).reshape(-1, 600)
            w = train(
                D,
                B.w.repeat_interleave(10, 0),
                own,
                gen,
                orders=[r(o).reshape(-1, 600) for o in order],
            ).reshape(B.R, 10, P)
            B.w = w.mean(1)
            E.w = B.w.reshape(E.R, G, P)[:, 14]
            E.round += 1
            q = g.reshape(E.R, G, 10)[:, 14]
            E.last.scatter_(1, q, float(E.round))
            E.times.scatter_add_(
                1, q, torch.ones_like(q, dtype=torch.float)
            )  # the common groups follow the first branch of the agent
            c = hits(B.w, D.X[D.reward], D.Y[D.reward])
            A.append((c.sum(1) / 20).reshape(E.R, G))
    A = torch.stack(A, -1)
    d = true - 0.1
    row = torch.arange(E.R, device=dev)[:, None, None]
    even = -(d[row, S].mean(2) ** 2).sum(-1)
    ownv = -(d[row, S] ** 2).sum(-1).mean(-1)
    new = x[row, S][..., 0, 13].mean(-1)
    corr = lambda u, v: (
        torch.stack([torch.corrcoef(torch.stack([i, j]))[0, 1] for i, j in zip(u, v)])
        .nanmean()
        .item()
    )
    res.append(dict(t=t, acc=A.double().cpu().numpy().round(2).tolist()))
    print(
        f"{time.time() - t0:.0f}s {a.data} after round {t}; h = rounds after the choice"
    )
    for h in range(a.ahead):
        y = A[..., h]
        z = (y - y[:, :14].mean(1, keepdim=True)) / y[:, :14].std(1, keepdim=True)
        print(
            f"  h {h + 1}: sd between random groups {y[:, :14].std(1).mean():.2f}; r with the reward at once {corr(y, A[..., 0]):+.2f}, evenness {corr(y, even):+.2f}, own evenness {corr(y, ownv):+.2f}, new devices {corr(y, new):+.2f}; agent {(y[:, 14:22].mean(1) - y[:, :14].mean(1)).mean():+.2f} points ({z[:, 14:22].mean():+.2f} sd), even mix {(y[:, 22:].mean(1) - y[:, :14].mean(1)).mean():+.2f} ({z[:, 22:].mean():+.2f} sd)",
            flush=True,
        )
    json.dump(res, open(a.out, "w"))
