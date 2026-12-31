"""Print the numbers of the research page that are in none of the charts.

make_csv.py prints those behind the charts. Rounds to a target: the first round from
which the accuracy stays there for three rounds."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
FAVOR = RESULTS.parents[2] / "favor/results/favor-mnist.csv"


def load(name):
    return json.load(open(RESULTS / f"{name}.json"))


def rounds_to(curve, target, stay=3):
    """Never reached counts as one round more than the run has."""
    for i in range(len(curve) - stay + 1):
        if min(curve[i : i + stay]) >= target:
            return i + 1
    return len(curve) + 1


def curves(path, *keys):
    """The accuracy of every run, in the order of the rounds."""
    runs = defaultdict(list)
    for row in csv.DictReader(open(path)):
        runs[tuple(row[key] for key in keys)].append(float(row["accuracy"]))
    return runs


print("Favor built again, rounds to 97%, seeds 2 to 6")
runs = curves(FAVOR, "method", "seed")
for method in ("fedavg", "kcenter", "favor"):
    hits = [rounds_to(c, 0.97) for (m, _), c in runs.items() if m == method]
    print(f"  {method}: {hits}, median {np.median(hits):g}")

print("Accuracy of single models against that of their group, 80% one label")
for q in load("probe-share80")["probe"]:
    single = np.array(q["single"])[np.array(q["sets"])].mean(1)
    r = np.corrcoef(single, q["scores"])[0, 1]
    print(f"  round {q['round']}: {len(single)} groups, correlation {r:.2f}")

print(
    "In Plato: rounds to the higher target, first round there, mean and last accuracy"
)
runs = curves(RESULTS / "favor2-plato.csv", "data", "method", "split")
for data, target, window in (("mnist", 97, 40), ("fashion", 80, 60)):
    for method in ("Favor 2", "Oort", "AFL", "Random"):
        c = [v for k, v in runs.items() if k[:2] == (data, method)]
        hits = [rounds_to(x, target) for x in c]
        first = [rounds_to(x, target, 1) for x in c]
        mean, end = np.mean([x[:window] for x in c]), np.mean([x[-1] for x in c])
        print(
            f"  {data} {method}: {hits}, median {np.median(hits):g}; first {first}; "
            f"rounds 1-{window} {mean:.1f}, last round {end:.2f}"
        )

print("Exploration factor of Oort, simulator, MNIST")
for method, c in load("oort-exploration").items():
    hits = [rounds_to(x, 97) for x in c]
    print(f"  {method}: accuracy {np.mean(c):.2f}, to 97% {np.median(hits):g}")

print("First contacts exchanged between the devices, splits 200-219, one choice")
for data in ("mnist", "fashion"):
    for name in ("dev", "leak"):
        for method, choices in load(f"{name}-{data}").items():
            print(f"  {data} {method}: accuracy {np.mean(choices['0']['test']):.2f}")

print("Even mix with the true labels, splits 200-219, one choice")
for method, choices in load("yardsticks-mnist").items():
    c = choices["0"]["test"]
    hits = np.median([rounds_to(x, 97) for x in c])
    print(f"  {method}: accuracy {np.mean(c):.2f}, to 97% {hits:g}")

print("Uneven data, larger model: median rounds to 97% (MNIST), 80% (Fashion-MNIST)")
for data, target in (("mnist", 97), ("fashion", 80)):
    for level in ("0.1", "0.3"):
        found = defaultdict(list)
        for file in sorted(RESULTS.glob(f"probe-{data}-{level}*.json")):
            for method, seeds in json.load(open(file))["curves"].items():
                found[method] += [rounds_to(c, target) for c in seeds.values()]
        for method in ("random", "est10"):
            hits = found[method]
            print(f"  {data} {level} {method}: {hits}, median {np.median(hits):g}")

print("Label shares read from the first contact: correlation with the true shares")
for file in sorted(RESULTS.glob("probe-*.log")):
    r = re.findall(r"always even.* r ([\d.]+)", file.read_text())
    if r:
        print(f"  {file.stem}: {min(r)} to {max(r)}")
