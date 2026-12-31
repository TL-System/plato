"""The agent: scores every device, given the devices picked so far. The same weights for
every device and every class."""

import math

from fed import last_layer
from safetensors.torch import load_file
from sim import *


def mlp(*d):
    return torch.nn.Sequential(
        *[
            m
            for a, b in zip(d, d[1:])
            for m in (torch.nn.Linear(a, b), torch.nn.ReLU())
        ][:-1]
    )


def features(contact, w, w0, last, times, rnd, K):
    """What the server knows, normalised within each run: contact [R, N, C, 12] -> per
    device and class [R, N, C, 19]."""
    R, N, C = contact.shape[:3]
    f = (contact - contact.mean((1, 2), keepdim=True)) / contact.std(
        (1, 2), keepdim=True
    ).clamp_min(1e-9)
    rnd = torch.as_tensor(rnd, device=dev, dtype=torch.float).expand(R)[:, None]
    ago = torch.where(last < 0, torch.zeros_like(last), torch.log1p(rnd - last))
    h = torch.stack([ago, (last < 0).float(), times / (1 + rnd * K / N)], -1)
    g = last_layer(w, w0)[..., :3]
    g = (g - g.mean(1, keepdim=True)) / g.std(1, keepdim=True).clamp_min(1e-9)
    return torch.cat(
        [
            f,
            h[:, :, None].expand(-1, -1, C, -1),
            g[:, None].expand(-1, N, -1, -1),
            (torch.log1p(rnd) / 4)[..., None, None].expand(-1, N, C, 1),
        ],
        -1,
    )


class Net(torch.nn.Module):
    def __init__(self, d=32, dims=19, drop=(), blind=False):
        super().__init__()
        self.d, self.drop, self.blind = d, tuple(drop), blind
        self.a, self.b = mlp(dims, 64, d), mlp(3 * d, 64, d)
        self.phi, self.rho = mlp(4 * d + 1, 64, 64), mlp(128, 64, 1)

    def encode(self, x):
        """[R, N, C, dims] -> [R, N, C, d]"""
        if self.drop:
            x = x.clone()
            x[..., list(self.drop)] = 0
        a = F.relu(self.a(x))
        return self.b(
            torch.cat(
                [
                    a,
                    a.mean(-2, keepdim=True).expand_as(a),
                    a.amax(-2, keepdim=True).expand_as(a),
                ],
                -1,
            )
        )

    def q(self, e, s, m, k, K):
        """Value of adding the devices e [..., C, d] to groups with the sum s [..., C,
        d]; m the mean over all devices; k devices are in the group."""
        if self.blind:
            s = s * 0
            k = 0
        n = (
            torch.as_tensor(k, device=e.device, dtype=torch.float)
            .expand(e.shape[:-2])[..., None, None]
            .expand(*e.shape[:-1], 1)
            / K
        )
        z = self.phi(torch.cat([e, s / K, (s + e) / K, m, n], -1))
        return self.rho(torch.cat([z.mean(-2), z.amax(-2)], -1)).squeeze(-1)

    def pick(self, x, K, gen, first="greedy", temp=0.0, eps=0.0, groups=1):
        """Pick groups one device after another: [R, groups, K]. temp > 0 draws from the
        scores, eps mixes in random picks."""
        e = self.encode(x)
        R, N, C, d = e.shape
        m = e.mean(1, keepdim=True)[:, None]
        at = torch.arange(R, device=dev)[:, None]
        s = torch.zeros(R, groups, C, d, device=dev)
        used = torch.zeros(R, groups, N, dtype=torch.bool, device=dev)
        out = []
        for k in range(K):
            q = self.q(
                e[:, None].expand(-1, groups, -1, -1, -1),
                s[:, :, None].expand(-1, -1, N, -1, -1),
                m.expand(-1, groups, N, -1, -1),
                k,
                K,
            )
            if temp:
                q = (
                    q / temp
                    - (
                        -torch.rand(q.shape, device=dev, generator=gen)
                        .clamp_min(1e-9)
                        .log()
                    ).log()
                )
            r = torch.rand(q.shape, device=dev, generator=gen)
            go = torch.rand(R, groups, 1, device=dev, generator=gen) < eps
            q = torch.where(go | (first == "random" and k == 0), r, q).masked_fill(
                used, -torch.inf
            )
            i = q.argmax(-1)
            out.append(i)
            used.scatter_(2, i[..., None], True)
            s = s + e[at, i]
        return torch.stack(out, -1)

    def path(self, x, sets):
        """Q of every pick along given ordered groups. x [B, N, C, dims], sets [B, G, K]
        -> [B, G, K]"""
        e = self.encode(x)
        B, G, K = sets.shape
        m = e.mean(1)[:, None, None].expand(B, G, K, -1, -1)
        p = e[torch.arange(B, device=dev)[:, None, None], sets]
        s = p.cumsum(2) - p
        return self.q(p, s, m, torch.arange(K, device=dev), K)

    def best(self, x, sets, k):
        """Scores of all devices after the first k [B, G] picks of the groups: [B, G,
        N]; picked devices are -inf."""
        e = self.encode(x)
        B, G, K = sets.shape
        N = e.shape[1]
        p = e[torch.arange(B, device=dev)[:, None, None], sets]
        inside = torch.arange(K, device=dev) < k[..., None]
        s = (p * inside[..., None, None]).sum(2)
        q = self.q(
            e[:, None].expand(-1, G, -1, -1, -1),
            s[:, :, None].expand(-1, -1, N, -1, -1),
            e.mean(1)[:, None, None].expand(-1, G, N, -1, -1),
            k[..., None],
            K,
        )
        used = (
            torch.zeros(B, G, N, device=dev).scatter_add_(2, sets, inside.float()) > 0
        )
        return q.masked_fill(used, -torch.inf)

    def logits(self, x, sets):
        """Scores of all devices before every pick of ordered groups: x [B, N, C, dims],
        sets [B, G, K] -> [B, G, K, N]; picked devices are -inf."""
        e = self.encode(x)
        B, G, K = sets.shape
        N = e.shape[1]
        p = e[torch.arange(B, device=dev)[:, None, None], sets]
        s = p.cumsum(2) - p
        big = lambda t: t[:, :, :, None].expand(-1, -1, -1, N, -1, -1)
        q = self.q(
            e[:, None, None].expand(-1, G, K, -1, -1, -1),
            big(s),
            e.mean(1)[:, None, None, None].expand(-1, G, K, N, -1, -1),
            torch.arange(K, device=dev)[:, None].expand(K, N),
            K,
        )
        hot = F.one_hot(sets, N)
        return q.masked_fill((hot.cumsum(2) - hot) > 0, -torch.inf)

    def logp(self, x, sets, temp=1.0):
        """Log-probability and entropy of every pick: [B, G, K] each."""
        l = (self.logits(x, sets) / temp).log_softmax(-1)
        p = l.exp()
        return l.gather(-1, sets[..., None]).squeeze(-1), -(
            p * l.masked_fill(p == 0, 0)
        ).sum(-1)


FORMS = {
    "full": {},
    "nocontact": dict(drop=range(12)),
    "nohistory": dict(drop=range(12, 15)),
    "noglobal": dict(drop=(15, 16, 17)),
    "contactonly": dict(drop=range(12, 19)),
    "blind": dict(blind=True),
}


def load(path):
    """A stored agent; the form of its network is in the file name
    (name@form.safetensors)."""
    net = Net(
        **FORMS[
            path.rsplit("/", 1)[-1].removesuffix(".safetensors").partition("@")[2]
            or "full"
        ]
    ).to(dev)
    net.load_state_dict(load_file(path, device=str(dev)))
    return net
