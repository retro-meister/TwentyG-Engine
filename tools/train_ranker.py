"""Fit a linear preference model to sweep's rollout comparisons."""

import argparse
import csv
import math
from pathlib import Path
import random


def read_pairs(path):
    with path.open(newline="") as source:
        reader = csv.reader(source)
        _, _, *names = next(reader)
        return names, [
            (int(seed), int(prefer_first), tuple(map(float, features)))
            for seed, prefer_first, *features in reader
        ]


def fit(rows, count, rng):
    scales = [
        max(0.05, math.sqrt(sum(features[i] ** 2 for _, _, features in rows) / len(rows)))
        for i in range(count)
    ]
    training = [
        (1 if prefer else -1, [value / scale for value, scale in zip(features, scales)])
        for _, prefer, features in rows
    ]
    weights = [0.0] * count
    for epoch in range(24):
        rng.shuffle(training)
        rate = 0.015 / math.sqrt(1 + epoch)
        for sign, features in training:
            margin = sign * sum(weight * value for weight, value in zip(weights, features))
            gradient = sign / (1 + math.exp(max(-40, min(40, margin))))
            for i, value in enumerate(features):
                weights[i] += rate * (gradient * value - 0.002 * weights[i])
    return [weight / scale for weight, scale in zip(weights, scales)]


def accuracy(rows, weights):
    return sum(
        (sum(weight * value for weight, value in zip(weights, features)) >= 0) == prefer
        for _, prefer, features in rows
    ) / len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    names, examples = read_pairs(args.pairs)
    seeds = sorted({seed for seed, _, _ in examples})
    if len(seeds) < 2:
        parser.error("need comparisons from at least two seeds")
    rng = random.Random(20)
    rng.shuffle(seeds)
    validation_seeds = set(seeds[:max(1, len(seeds) // 5)])
    training = [row for row in examples if row[0] not in validation_seeds]
    validation = [row for row in examples if row[0] in validation_seeds]
    weights = fit(training, len(names), rng)
    args.model.write_text(" ".join(f"{weight:.9g}" for weight in weights) + "\n")
    heuristic = [1.0] + [0.0] * (len(names) - 1)
    print(f"Fit {len(names)} weights from {len(training)} comparisons on {len(seeds) - len(validation_seeds)} seeds")
    print(f"Validation on {len(validation)} comparisons from {len(validation_seeds)} separate seeds")
    print(f"Agreement with rollouts: heuristic {accuracy(validation, heuristic):.1%}, learned {accuracy(validation, weights):.1%}")
    for name, weight in zip(names, weights):
        print(f"{name:22} {weight:+.4f}")


if __name__ == "__main__":
    main()
