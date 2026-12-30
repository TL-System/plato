"""Summarize comparison CSVs in <dataset>_<concentration>_s<seed>_<method>/."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def first(curve: list[float], target: float, stay: int = 1) -> int | None:
    """First round of a run of consecutive scores at or above the target."""
    for i in range(len(curve) - stay + 1):
        if min(curve[i : i + stay]) >= target:
            return i + 1
    return None


def _median(rounds: list[int | None]) -> float | str:
    value = median(r if r is not None else float("inf") for r in rounds)
    return "unreached" if value == float("inf") else value


def summarize(root: Path) -> None:
    """Report each split and the mean accuracy over the common round window."""
    runs = defaultdict(dict)
    for path in root.glob("*/*.csv"):
        dataset, alpha, seed, method = path.parent.name.rsplit("_", 3)
        with path.open(newline="") as file:
            curve = [float(row["accuracy"]) * 100 for row in csv.DictReader(file)]
        if curve:
            splits = runs[dataset, alpha, method]
            number = int(seed.removeprefix("s"))
            if len(curve) > len(splits.get(number, [])):
                splits[number] = curve

    for (dataset, alpha, method), splits in sorted(runs.items()):
        curves = [splits[seed] for seed in sorted(splits)]
        window, targets = (40, (95, 97)) if dataset == "MNIST" else (60, (75, 80))
        window = min(window, min(map(len, curves)))
        scores = [mean(curve[:window]) for curve in curves]
        print(
            f"{dataset} {alpha} {method}, splits {sorted(splits)}, "
            f"accuracy rounds 1-{window} {[round(x, 2) for x in scores]}, "
            f"mean {mean(scores):.2f}%"
        )
        for target in targets:
            hits = [first(curve, target) for curve in curves]
            held = [first(curve, target, 3) for curve in curves]
            print(
                f"  {target}%: first {hits} median {_median(hits)}, "
                f"held {held} median {_median(held)}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
