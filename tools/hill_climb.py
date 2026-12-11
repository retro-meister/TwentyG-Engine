"""Tune 20G checkpoint weights against the release build of sweep."""

import argparse
import csv
import io
import os
from pathlib import Path
from statistics import median
import subprocess


START = (75, 525, 230, 95, 510, 250, 0)
STEPS = (25, 140, 130, 30, 160, 150, 60)
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "target" / "hill-climb"


def evaluate(weights, split, games, offset, workers, label):
    encoded = ",".join(map(str, weights))
    result = subprocess.run(
        [
            str(ROOT / "target" / "release" / "sweep"), "20g",
            f"checkpoint:{encoded}", split, str(games), "999", str(workers),
            str(offset),
        ],
        check=True, capture_output=True, text=True,
    )
    (OUTPUT / f"{label}-{encoded}.csv").write_text(result.stdout)
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    gm_times = [int(row["frames"]) for row in rows if row["grade"] == "GM"]
    both = sum(row["passed_300"] == row["passed_500"] == "true" for row in rows)
    finished = sum(row["level"] == "999" for row in rows)
    first = sum(row["passed_300"] == "true" for row in rows)
    progress = sum(int(row["level"]) for row in rows)
    median_time = median(gm_times) if gm_times else 0
    print(
        f"{label:15} {encoded:28} GM {len(gm_times)}/{games}, "
        f"both {both}, finished {finished}, first {first}, median GM frames {median_time}",
        flush=True,
    )
    return len(gm_times), both, finished, first, progress, -median_time


def neighbors(weights, steps):
    for index, step in enumerate(steps):
        for direction in (-1, 1):
            value = max(0, weights[index] + direction * step)
            if value != weights[index]:
                yield weights[:index] + (value,) + weights[index + 1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--screen", type=int, default=96)
    parser.add_argument("--confirm", type=int, default=256)
    parser.add_argument("--holdout", type=int, default=512)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error("counts and worker settings must be positive")
    if 256 + args.screen + args.confirm > 32768 or 512 + args.holdout > 32768:
        parser.error("requested seed windows exceed the available split")

    subprocess.run(["cargo", "build", "--release", "--bin", "sweep"], cwd=ROOT, check=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    screened = {}
    current = START
    steps = STEPS
    for round_number in range(1, args.rounds + 1):
        candidates = [current, *neighbors(current, steps)]
        for candidate in candidates:
            if candidate not in screened:
                screened[candidate] = evaluate(
                    candidate, "tune", args.screen, 256, args.workers, f"round-{round_number}",
                )
        current = max(candidates, key=screened.__getitem__)
        print(f"Round {round_number} leader {current}", flush=True)
        steps = tuple(max(1, step // 2) for step in steps)

    shortlist = [START, *sorted(
        (weights for weights in screened if weights != START),
        key=screened.__getitem__, reverse=True,
    )[:3]]
    confirmed = {
        weights: evaluate(weights, "tune", args.confirm, 256 + args.screen, args.workers, "confirm")
        for weights in shortlist
    }
    winner = max(shortlist, key=confirmed.__getitem__)
    challenger = max(shortlist[1:], key=confirmed.__getitem__)
    print(f"Selected on tuning seeds {winner}", flush=True)
    for weights in (START, challenger):
        evaluate(weights, "holdout", args.holdout, 512, args.workers, "holdout")


if __name__ == "__main__":
    main()
