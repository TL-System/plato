"""Turn the results into the CSV files of the charts, and print the numbers behind them.

make_csv.py [folder with the results] [folder for the CSV files] [folder of compare.py]

With the third folder, the results of the runs in Plato are collected into
favor2-plato.csv."""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else results
NAMES = {"random": "Random", "est10": "Even mix"}
TARGET = {"mnist": (95, 97), "fashion": (75, 80)}
T = {"mnist": 40, "fashion": 60}


def rounds_to(c, t, stay=3):
    ok = np.asarray(c) >= t
    return next(
        (i + 1 for i in range(len(ok) - stay + 1) if ok[i : i + stay].all()), None
    )


def write(name, head, rows):
    with open(f"{out}/{name}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)


def boot(d):
    q = np.random.default_rng(0)
    d = np.asarray(d)
    return np.percentile(
        d[q.integers(len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5]
    )


acc, rnd = [], []
for data in ("mnist", "fashion"):
    J = json.load(open(results / f"final-{data}.json"))
    A = {}
    for m, o in J.items():
        A[NAMES.get(m, "Favor 2")] = np.array([o[k]["test"] for k in sorted(o)])
        print(
            data,
            m,
            "choices, splits, rounds",
            A[NAMES.get(m, "Favor 2")].shape,
            "used",
            [round(o[k]["used"], 1) for k in sorted(o)],
        )
    R = {}
    for m, a in A.items():
        s = a.mean(0)  # per split: the mean over the choices
        for r in range(s.shape[1]):
            acc.append([data, m, r + 1, round(np.median(s[:, r]), 3)])
        for t in TARGET[data]:
            x = np.array([[rounds_to(c, t) or T[data] + 1 for c in ch] for ch in a])
            R[m, t] = v = x.mean(0)
            for i, z in enumerate(v):
                rnd.append([data, t, m, i + 1, round(z, 3)])
            print(
                f"  {m} to {t}: median {np.median(v):.2f} range {v.min():.2f}-{v.max():.2f}; runs that never reach it {(x > T[data]).sum()} of {x.size}; median of all runs {np.median(x)}"
            )
        print(
            f"  {m}: mean accuracy over the rounds {a.mean():.2f}; last round {a[..., -1].mean():.2f}; last ten {a[..., -10:].mean():.2f}; round 5: {np.median(s[:, 4]):.1f}, round 10: {np.median(s[:, 9]):.1f}"
        )
    for a, b in (
        ("Favor 2", "Random"),
        ("Favor 2", "Even mix"),
        ("Even mix", "Random"),
    ):
        d = A[a].mean((0, 2)) - A[b].mean((0, 2))
        l, h = boot(d)
        print(
            f"  {a} - {b}: accuracy {d.mean():+.2f} [{l:+.2f}, {h:+.2f}], better in {(d > 0).sum()} of {len(d)}"
        )
        for t in TARGET[data]:
            x, y = R[a, t], R[b, t]
            p = (x - y) / y * 100
            l, h = boot(p)
            l2, h2 = boot(x - y)
            print(
                f"     to {t}: {np.median(x):.2f} / {np.median(y):.2f}: ratio of medians {(np.median(x) / np.median(y) - 1) * 100:+.0f}%, paired median {np.median(p):+.0f}%, mean {p.mean():+.0f}% [{l:+.0f}, {h:+.0f}], rounds {(x - y).mean():+.2f} [{l2:+.2f}, {h2:+.2f}]; fewer in {(x < y).sum()}, same {(x == y).sum()}, more {(x > y).sum()}"
            )
write("favor2-accuracy", ["data", "method", "round", "median"], acc)
write("favor2-rounds", ["data", "target", "method", "split", "rounds"], rnd)
# What the agent needs: the last line of each form in the fits.
parts = []
for data in ("mnist", "fashion"):
    s = open(results / f"fit-{data}.log").read()
    for key, name in (
        ("mc", "full"),
        ("mc@nohistory", "no history"),
        ("mc@noglobal", "no global model"),
        ("mc@nocontact", "no first contact"),
    ):
        v = re.findall(rf"^{key}:\d+ (\d+) steps .*?random groups (-?[\d.]+)", s, re.M)
        parts.append([data, name, v[-1][1]])
        print(data, name, v[-1])
write("favor2-parts", ["data", "form", "correlation"], parts)
once = []
for line in open(results / "oneshot-mnist.log"):
    m = re.match(
        r"round (\d+):.*even, reader \+([\d.]+), \S*mnist-agent\.safetensors \+([\d.]+)",
        line,
    )
    if m:
        once += [[m[1], "Even mix", m[2]], [m[1], "Favor 2", m[3]]]
write("favor2-once", ["round", "method", "gain"], once)
last = []
for x in json.load(open(results / "branch-mnist.json")):
    a = np.array(x["acc"])
    r = a[:, :14].mean(1)
    for n, g in (
        ("Favor 2", a[:, 14:22].mean(1) - r),
        ("Even mix", a[:, 22:].mean(1) - r),
    ):
        last += [
            [x["t"], h, n, round(v, 3)]
            for h, v in enumerate(g.mean(0))
            if x["t"] == 2 and h
        ]
        print(
            "after round",
            x["t"],
            n,
            "at once",
            g[:, 0].mean().round(2),
            "then in sum",
            g[:, 1:].sum(1).mean().round(2),
            "per run",
            g[:, 1:].sum(1).round(2),
        )
write("favor2-lasting", ["after_round", "rounds_later", "method", "points"], last)
# The runs in Plato: one folder for each run, <data set>_<concentration>_s<split>_<method>.
if len(sys.argv) > 3:
    rows = []
    names = {"favor2": "Favor 2", "oort": "Oort", "afl": "AFL", "random": "Random"}
    for folder in sorted(Path(sys.argv[3]).glob("*/")):
        data, _, split, method = folder.name.split("_")
        data = {"MNIST": "mnist", "FashionMNIST": "fashion"}[data]
        run = max(folder.glob("*.csv"), key=lambda file: file.stat().st_size)
        for r in csv.DictReader(open(run), skipinitialspace=True):
            accuracy = f"{round(float(r['accuracy']) * 100, 2):g}"
            rows.append([data, split[1:], names[method], int(r["round"]), accuracy])
    write("favor2-plato", ["data", "split", "method", "round", "accuracy"], rows)
