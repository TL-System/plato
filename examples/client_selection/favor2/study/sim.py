"""Many federated trainings at once on one graphics card.

LeNet-5, Dirichlet split, SGD with learning rate 0.01 and momentum 0.5, batches of 10,
5 epochs. A model is one row of a [M, 61706] matrix. This is the simulator of the
study. Plato and the Favor 2 example do not use it.
"""

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

dev = torch.device(os.environ.get("FAVOR2_DEVICE", "cuda"))
REPO = str(Path(__file__).resolve().parents[4])
DATA = Path(os.environ.get("FAVOR2_DATA", os.path.join(REPO, "runtime/data")))
SHAPES = [
    ("conv1.weight", (6, 1, 5, 5)),
    ("conv1.bias", (6,)),
    ("conv2.weight", (16, 6, 5, 5)),
    ("conv2.bias", (16,)),
    ("conv3.weight", (120, 16, 5, 5)),
    ("conv3.bias", (120,)),
    ("fc4.weight", (84, 120)),
    ("fc4.bias", (84,)),
    ("fc5.weight", (10, 84)),
    ("fc5.bias", (10,)),
]
SIZES = [int(np.prod(s)) for _, s in SHAPES]
P = sum(SIZES)
NAMES = {"mnist": "MNIST", "fashion": "FashionMNIST"}


def read_idx(path):
    b = path.read_bytes()
    nd = b[3]
    dims = [int.from_bytes(b[4 + 4 * i : 8 + 4 * i], "big") for i in range(nd)]
    return torch.from_numpy(
        np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims).copy()
    )


class Data:
    """Images on the card. The training set is cut once: 10,000 server images
    (8,000 for simulated devices, 2,000 for the reward), 50,000 for real devices."""

    def __init__(self, name):
        root = DATA / NAMES[name] / "raw"
        norm = lambda x: ((x.float() / 255 - 0.1307) / 0.3081).reshape(-1, 784).to(dev)
        self.name = name
        self.X, self.Y = (
            norm(read_idx(root / "train-images-idx3-ubyte")),
            read_idx(root / "train-labels-idx1-ubyte").long().to(dev),
        )
        self.Xt, self.Yt = (
            norm(read_idx(root / "t10k-images-idx3-ubyte")),
            read_idx(root / "t10k-labels-idx1-ubyte").long().to(dev),
        )
        perm = torch.from_numpy(np.random.default_rng(0).permutation(60000)).to(dev)
        self.learn, self.reward, self.real = perm[:8000], perm[8000:10000], perm[10000:]

    def split(self, seed, alpha=0.1, devices=100, size=600, pool="learn"):
        """Each device draws label shares from a Dirichlet distribution, then `size`
        images without replacement with these weights (as Plato's sampler)."""
        pool = getattr(self, pool)
        # The splits of the Favor paper: "share0.8" = 80% of a device's images have one
        # label, "share1" = all of them.
        if isinstance(alpha, str):
            import sys

            sys.path.insert(0, os.path.join(REPO, "examples/client_selection/favor"))
            from favor_data import build_client_partitions

            p = build_client_partitions(
                self.Y[pool].cpu().numpy(),
                devices,
                size,
                seed,
                dominant_share=float(alpha[5:]),
            )
            return pool[torch.tensor([p[i + 1] for i in range(devices)], device=dev)]
        shares = np.random.default_rng(seed).dirichlet(np.repeat(alpha, 10), devices)
        return self.draw(torch.tensor(shares, device=dev), pool, seed, size)

    def draw(self, shares, pool, seed, size=600):
        gen = torch.Generator(dev).manual_seed(seed)
        lw = shares.clamp_min(1e-30).log()[:, self.Y[pool]]
        u = torch.rand(
            lw.shape, device=dev, generator=gen, dtype=torch.double
        ).clamp_min(1e-300)
        return pool[(lw - (-u.log()).log()).topk(size, 1).indices]

    def counts(self, own):
        return F.one_hot(self.Y[own], 10).sum(-2).float()


def start(seed):
    """The start weights of plato.models.lenet5 for this seed, as one row."""
    import sys

    sys.path.insert(0, REPO)
    from plato.models.lenet5 import Model

    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    m = Model()
    torch.random.set_rng_state(state)
    sd = m.state_dict()
    assert [k for k in sd] == [k for k, _ in SHAPES]
    return torch.cat([sd[k].reshape(-1) for k, _ in SHAPES]).to(dev)


def cut(w):
    return [p.reshape(w.shape[0], *s) for p, (_, s) in zip(w.split(SIZES, 1), SHAPES)]


def forward(w, x):
    """Logits [M, B, 10] of M models on their own images x [M, B, 784].
    w is a list of [M, ...] tensors."""
    m, b = x.shape[:2]
    w1, b1, w2, b2, w3, b3, w4, b4, w5, b5 = w
    h = F.conv2d(
        x.transpose(0, 1).reshape(b, m, 28, 28),
        w1.reshape(m * 6, 1, 5, 5),
        b1.reshape(-1),
        padding=2,
        groups=m,
    )
    h = F.max_pool2d(F.relu(h), 2)
    h = F.conv2d(h, w2.reshape(m * 16, 6, 5, 5), b2.reshape(-1), groups=m)
    h = F.max_pool2d(F.relu(h), 2).reshape(b, m, 400).transpose(0, 1)
    h = F.relu(torch.baddbmm(b3[:, None], h, w3.reshape(m, 120, 400).transpose(1, 2)))
    h = F.relu(torch.baddbmm(b4[:, None], h, w4.transpose(1, 2)))
    return torch.baddbmm(b5[:, None], h, w5.transpose(1, 2))


def make_step(fwd=forward, amp=None, compiled=True):
    def loss(w, x, y):
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            z = fwd(cut(w), x)
        return (
            F.cross_entropy(z.float().reshape(-1, 10), y.reshape(-1), reduction="sum")
            / x.shape[1]
        )

    def step(w, v, x, y):
        (g,) = torch.autograd.grad(loss(w.requires_grad_(), x, y), w)
        with torch.no_grad():
            v = v * 0.5 + g
            return (w - 0.01 * v).detach(), v.detach()

    return torch.compile(step, dynamic=False) if compiled else step


_step = {}
CHUNK = 100


@torch.enable_grad()
def train(D, w0, own, gen, epochs=5, batches=None, step=None, orders=None, batch=10):
    """Train M models from their own start rows w0 [M, P] on their images own [M, n].
    `batches`: only so many batches of the first epoch."""
    if len(w0) > CHUNK:
        return torch.cat(
            [
                train(
                    D,
                    w0[i : i + CHUNK],
                    own[i : i + CHUNK],
                    gen,
                    epochs,
                    batches,
                    step,
                    None if orders is None else [o[i : i + CHUNK] for o in orders],
                    batch,
                )
                for i in range(0, len(w0), CHUNK)
            ]
        )
    if step is None:
        step = _step.setdefault(
            (len(w0), batch),
            make_step(compiled=len(w0) % 50 == 0 and dev.type == "cuda"),
        )
    w, v = w0.clone(), torch.zeros_like(w0)
    m, n = own.shape
    for e in range(1 if batches else epochs):
        order = (
            orders[e]
            if orders is not None
            else torch.rand(m, n, device=dev, generator=gen).argsort(1)
        )
        rows = own.gather(1, order)
        for s in range(0, (batches * batch) if batches else n, batch):
            r = rows[:, s : s + batch]
            w, v = step(w, v, D.X[r], D.Y[r])
    return w


@torch.no_grad()
def hits(w, X, Y, chunk=100, by="acc"):
    """Per model and class: how many of the images X are classified right (or the summed
    probability / log-likelihood of the right class)."""
    out = []
    hot = F.one_hot(Y, 10).float()
    for part in w.split(chunk):
        t = torch.zeros(len(part), 10, device=dev)
        for x, y, h in zip(X.split(500), Y.split(500), hot.split(500)):
            z = forward(cut(part), x.expand(len(part), *x.shape))
            q = (
                (z.argmax(-1) == y).float()
                if by == "acc"
                else (z.softmax(-1) if by == "p" else z.log_softmax(-1))[
                    :, torch.arange(len(y)), y
                ]
            )
            t = t + q @ h
        out.append(t)
    return torch.cat(out)


def test_acc(D, w):
    return hits(w, D.Xt, D.Yt).sum(1) / len(D.Yt) * 100
