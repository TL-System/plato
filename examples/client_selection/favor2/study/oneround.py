"""Learning from one-round rewards: in a scored state all devices train once, then
hundreds of groups are averaged and scored on the reward images."""

import argparse
import json
import time

from agent import *
from fed import *
from safetensors.torch import save_file


def score(D, W, sets, chunk=200):
    """Right answers on the two halves of the reward images: W [N, P] trained devices,
    sets [G, K] -> [G, 2]."""
    x, y = D.X[D.reward], D.Y[D.reward]
    out = []
    for s in sets.split(chunk):
        w = W[s.reshape(-1)].reshape(*s.shape, P).mean(1)
        out.append(torch.stack([hits(w, x[i::2], y[i::2]).sum(1) for i in (0, 1)], 1))
    return torch.cat(out) / 1000 * 100


class Memory:
    """States and their scored groups."""

    def __init__(self):
        self.x, self.sets, self.acc, self.rnd, self.mix, self.seed = (
            [],
            [],
            [],
            [],
            [],
            [],
        )

    def add(self, x, sets, acc, rnd, mix, seed):
        for i in range(len(x)):
            self.x.append(x[i].half().cpu())
            self.sets.append(sets[i].cpu())
            self.acc.append(acc[i].cpu())
            self.rnd.append(rnd)
            self.mix.append(mix[i].cpu())
            self.seed.append(seed[i])

    def done(self, nrand):
        """Reward: accuracy minus the mean of the random groups of the state, over their
        standard deviation."""
        a = torch.stack(self.acc).mean(2).to(dev)
        r = a[:, :nrand]
        return (a - r.mean(1, keepdim=True)) / r.std(1, keepdim=True).clamp_min(0.05)


def shuffle(sets):
    return sets.gather(-1, torch.rand(sets.shape, device=dev).argsort(-1))


def learn(net, old, opt, x, sets, y, algo, steps, B=16, G=64, clip=4.0, K=10):
    """x, sets, y on the card: all states. mc: every pick aims at the reward of its
    group. dqn: double Q-learning over the picks, reward at the last one."""
    tot = 0
    for t in range(steps):
        b = torch.randint(len(x), (B,), device=dev)
        g = torch.randint(sets.shape[1], (B, G), device=dev)
        s = shuffle(sets[b[:, None], g])
        r = y[b[:, None], g].clamp(-clip, clip)
        xb = x[b].float()
        q = net.path(xb, s)
        if algo == "mc":
            loss = F.smooth_l1_loss(q, r[..., None].expand_as(q))
        else:
            k = torch.randint(1, K, (B, 16), device=dev)
            u = s[:, :16]
            with torch.no_grad():
                i = net.best(xb, u, k).argmax(-1, keepdim=True)
                target = old.best(xb, u, k).gather(2, i).squeeze(2)
            loss = F.smooth_l1_loss(q[..., -1], r) + F.smooth_l1_loss(
                q[:, :16].gather(2, k[..., None] - 1).squeeze(2), target
            )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        tot += loss.item() / steps
        with torch.no_grad():
            for a, c in zip(old.parameters(), net.parameters()):
                a.lerp_(c, 0.01)
    return tot


def ppo(net, opt, x, sets, y, epochs=4, G=50, ent=0.01, clip=0.2):
    """Policy gradient over the picks: x, ordered sets drawn from the policy and their
    rewards y (one state per row). Baseline: the mean of the state's own groups."""
    adv = (y - y.mean(1, keepdim=True)).clamp(-4, 4)
    with torch.no_grad():
        old = torch.cat([net.logp(a, b)[0] for a, b in zip(x.split(4), sets.split(4))])
    tot = h = 0
    for _ in range(epochs):
        for i in torch.randperm(len(x), device=dev).split(4):
            g = torch.randperm(sets.shape[1], device=dev)[:G]
            lp, en = net.logp(x[i], sets[i][:, g])
            r = (lp - old[i][:, g]).exp()
            d = adv[i][:, g][..., None]
            loss = (
                -torch.min(r * d, r.clamp(1 - clip, 1 + clip) * d).mean()
                - ent * en.mean()
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            tot += loss.item()
            h += en.mean().item()
    return h / epochs / -(-len(x) // 4)


def corr(a, b):
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-9)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="mnist")
    p.add_argument("--algo", default="dqn")
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--crowd", type=int, default=40)
    a = p.parse_args()
    D = Data(a.data)
    torch.manual_seed(a.seed)
    net, old = Net().to(dev), Net().to(dev)
    old.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), 1e-3 if a.algo != "ppo" else 5e-4)
    gen = torch.Generator(dev).manual_seed(a.seed)
    mem = Memory()
    t0 = time.time()
    it = 0
    NR = 50
    seed = 10000 + 20000 * a.seed
    while time.time() - t0 < a.minutes * 60:
        seeds = list(range(seed, seed + a.runs))
        seed += a.runs
        E = Fed(D, seeds, pool="learn", order=seeds[0])
        con = E.contact()
        mix = torch.stack([D.counts(o) / 600 for o in E.own])
        off = it % a.every
        prev = None
        log = []
        for r in range(a.rounds):
            x = features(con, E.w, E.w0, E.last, E.times, E.round, E.K)
            explore = torch.rand(E.R, device=dev, generator=gen) < max(
                0.3, 1 - it / 4
            )  # these runs go on with random groups
            crowd = (
                torch.rand(E.R, E.N, device=dev, generator=gen).topk(a.crowd, 1).indices
            )
            if prev is not None:
                free = ~(crowd[:, :, None] == prev[:, None]).any(2)
                keep = free.float().topk(a.crowd - E.K, 1).indices
                crowd = torch.cat([prev, crowd.gather(1, keep)], 1)
            x = x[E.at[:, None], crowd]  # only these devices train in a scored state
            rand = (
                torch.rand(E.R, NR, a.crowd, device=dev, generator=gen)
                .topk(E.K, 2)
                .indices
            )
            with torch.no_grad():
                if r % a.every == off:
                    own = torch.cat(
                        [
                            net.pick(x, E.K, gen, eps=e, first=f, groups=n, temp=h)
                            for e, f, n, h in (
                                ((0, "greedy", 1, 0), (0, "greedy", 49, 1.0))
                                if a.algo == "ppo"
                                else (
                                    (0, "greedy", 1, 0),
                                    (0, "random", 14, 0),
                                    (0.1, "random", 15, 0),
                                    (0.3, "random", 20, 0),
                                )
                            )
                        ],
                        1,
                    )
                    near = own[:, 1:11].clone()
                    if prev is not None:
                        near = torch.arange(E.K, device=dev).expand(E.R, 10, -1).clone()
                        # The last round's group (the first ten of the crowd), and nine
                        # groups that share its first five devices.
                        near[:, 1:, 5:] = (
                            5
                            + torch.rand(E.R, 9, a.crowd - 5, device=dev, generator=gen)
                            .topk(5, 2)
                            .indices
                        )
                    sets = torch.cat([rand, own, near], 1)
                    own_w = E.own[E.at[:, None], crowd].reshape(-1, E.own.shape[2])
                else:
                    sets = torch.cat(
                        [rand[:, :1], net.pick(x, E.K, gen, first="random")], 1
                    )
            if r % a.every == off:
                W = train(D, E.w.repeat_interleave(a.crowd, 0), own_w, E.gen).reshape(
                    E.R, a.crowd, P
                )
                acc = torch.stack([score(D, W[i], sets[i]) for i in range(E.R)])
                mem.add(x, sets, acc, r, mix[E.at[:, None], crowd], seeds)
                m = acc.mean(2)
                sd = m[:, :NR].std(1, keepdim=True)
                z = (m - m[:, :NR].mean(1, keepdim=True)) / sd
                half = corr(acc[:, :NR, 0], acc[:, :NR, 1]).mean()
                log.append(
                    [
                        r,
                        m[:, :NR].mean().item(),
                        sd.mean().item(),
                        half.item(),
                        z[:, NR].mean().item(),
                        z[:, NR + 1 : NR + 15].mean().item(),
                        z[:, NR + 50].mean().item(),
                        z[:, NR + 51 :].mean().item(),
                    ]
                )
                i = torch.where(
                    explore,
                    torch.zeros(E.R, dtype=torch.long, device=dev),
                    torch.full((E.R,), NR + 1, device=dev),
                )
                prev = sets[E.at, i]
                E.w = torch.stack([W[j][prev[j]].mean(0) for j in range(E.R)])
                prev = crowd.gather(1, prev)
                E.round += 1
                E.last.scatter_(1, prev, float(E.round))
                E.times.scatter_add_(1, prev, torch.ones_like(prev, dtype=torch.float))
            else:
                prev = crowd.gather(1, sets[E.at, (~explore).long()])
                E.step(prev)
        X, S, Y = (
            torch.stack(mem.x).to(dev),
            torch.stack(mem.sets).to(dev),
            mem.done(NR),
        )
        l = (
            learn(net, old, opt, X, S, Y, a.algo, a.steps)
            if a.algo != "ppo"
            else ppo(
                net,
                opt,
                X[-len(log) * a.runs :].float(),
                S[-len(log) * a.runs :, NR + 1 : NR + 50],
                Y[-len(log) * a.runs :, NR + 1 : NR + 50],
            )
        )
        it += 1
        print(
            f"{time.time() - t0:5.0f}s it {it} states {len(X)} {'entropy' if a.algo == 'ppo' else 'loss'} {l:.3f} | round: mean sd half-agreement | greedy, first random, last group again, half of it again (in sd) | "
            + "  ".join(
                f"{q[0]}: {q[1]:.1f} {q[2]:.2f} {q[3]:.2f} | {q[4]:+.2f} {q[5]:+.2f} {q[6]:+.2f} {q[7]:+.2f}"
                for q in log[::3]
            ),
            flush=True,
        )
        save_file(net.state_dict(), f"{a.name}.safetensors")
        if it % 5 == 0:
            torch.save(mem.__dict__, f"{a.name}-memory.pt")
    torch.save(mem.__dict__, f"{a.name}-memory.pt")
