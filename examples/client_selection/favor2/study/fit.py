"""Fit agents on stored states (no new training of devices): fit.py <memory.pt> <out
folder> <algo@form:steps[:seed]>,... Prints how well each orders the groups of splits
that were left out, and which group it builds there; then fits on all states and stores
the agent."""

import sys
import time

from oneround import *

paths, out, jobs = sys.argv[1].split("+"), sys.argv[2], sys.argv[3].split(",")
M = Memory()
for p in paths:
    for k, v in torch.load(p).items():
        getattr(M, k).extend(v)
NR = 50
X, S, Y = torch.stack(M.x).to(dev), torch.stack(M.sets).to(dev), M.done(NR)
mix = torch.stack(M.mix).to(dev)
seed = torch.tensor(M.seed)
rnd = torch.tensor(M.rnd, device=dev)
A = torch.stack(M.acc).to(dev)
te = (seed % 5 == 4).to(dev)
tr = ~te
row = lambda s: torch.arange(len(s), device=dev)[:, None, None]
print(
    len(X),
    "states,",
    len(seed.unique()),
    "splits;",
    int(te.sum()),
    "states for the check",
)
even = lambda s, m: ((m[row(s), s].mean(2) - 0.1) ** 2).sum(-1)
b = [0, 2, 5, 10, 20, 30, 40, 60]
print(
    "half-agreement of the reward by round",
    ", ".join(
        f"{r}-{q - 1}: {corr(A[:, :NR, 0], A[:, :NR, 1])[(rnd >= r) & (rnd < q)].mean():.2f}"
        for r, q in zip(b, b[1:])
        if ((rnd >= r) & (rnd < q)).any()
    ),
)
e = even(S, mix)
own = (
    ((mix - 0.1) ** 2)
    .sum(-1)[row(S)[..., 0:1].squeeze(-1), S.flatten(1)]
    .reshape(S.shape)
    .mean(-1)
)
ago = X[row(S)[..., 0], S.flatten(1)][:, :, 0, 12:15].float().reshape(*S.shape, 3)
say = lambda n, v: print(
    f"r with the reward, random groups of the left-out splits: {n}",
    ", ".join(
        f"rounds {r}-{q - 1}: {corr(v[:, :NR], Y[:, :NR])[te & (rnd >= r) & (rnd < q)].mean():+.2f}"
        for r, q in zip(b, b[1:])
        if (te & (rnd >= r) & (rnd < q)).any()
    ),
)
say("evenness of the true labels", -e)
say("own evenness of the devices", -own)
say("devices that never trained", ago[..., 1].mean(-1))
say("rounds since the last training", ago[..., 0].mean(-1))
gen = torch.Generator(dev).manual_seed(0)
rule = torch.stack([balance(mix[te], 10, gen) for _ in range(20)], 1)
print(
    f"unevenness of a group: random {e[te][:, :NR].mean():.4f}, even mix by true labels {even(rule, mix[te]).mean():.4f}"
)
for job in jobs:
    name, *rest = job.split(":")
    steps = int(rest[0])
    sd = int(rest[1]) if len(rest) > 1 else 0
    algo, _, form = name.partition("@")
    t0 = time.time()
    # even: capacity check, the target is the evenness of the true labels (not an agent)
    y = (
        -(e - e[:, :NR].mean(1, keepdim=True)) / e[:, :NR].std(1, keepdim=True)
        if algo.startswith("even")
        else Y
    )
    for final in (False, True):
        torch.manual_seed(sd)
        net, old = (
            Net(**FORMS[form or "full"]).to(dev),
            Net(**FORMS[form or "full"]).to(dev),
        )
        old.load_state_dict(net.state_dict())
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        use = torch.ones_like(tr) if final else tr
        for part in range(4):
            for q in opt.param_groups:
                q["lr"] = [1e-3, 1e-3, 3e-4, 1e-4][part]
            l = learn(
                net,
                old,
                opt,
                X[use],
                S[use],
                y[use],
                "mc" if algo.endswith("mc") else "dqn",
                steps // 4,
            )
            if not final:
                with torch.no_grad():
                    q = torch.cat(
                        [
                            net.path(a.float(), c)[..., -1]
                            for a, c in zip(X[te].split(8), S[te].split(8))
                        ]
                    )
                    g = torch.cat(
                        [net.pick(a.float(), 10, gen) for a in X[te].split(8)]
                    )
                    h = torch.cat(
                        [
                            net.pick(a.float(), 10, gen, first="random", groups=20)
                            for a in X[te].split(8)
                        ]
                    )
                print(
                    f"{job} {steps // 4 * (part + 1)} steps {time.time() - t0:.0f}s loss {l:.3f} | r on new splits: random groups {corr(q[:, :NR], y[te][:, :NR]).mean():.3f}, all {corr(q, y[te]).mean():.3f} | unevenness of its group: greedy {even(g, mix[te]).mean():.4f}, first random {even(h, mix[te]).mean():.4f}",
                    flush=True,
                )
    save_file(
        net.state_dict(),
        f"{out}/{algo}{sd or ''}{'@' + form if form else ''}.safetensors",
    )
