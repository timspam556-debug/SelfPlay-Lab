"""Exact small-board oracle and reproducible independently sampled position benchmark."""

import argparse
import json
import math
import random
import time
from functools import lru_cache
from pathlib import Path

from .game import State
from .model import Model
from .search import search, uniform_evaluator


@lru_cache(maxsize=250000)
def solve(s):
    """Exact minimax value from the active player's perspective."""
    outcome = s.outcome()
    if outcome is not None:
        return outcome * s.player
    best = -1
    for a in s.legal():
        best = max(best, -solve(s.play(a)))
        if best == 1:
            break
    return best


def optimal_moves(s):
    values = {a: -solve(s.play(a)) for a in s.legal()}
    best = max(values.values())
    return {a for a, v in values.items() if v == best}, best


def positions(count, seed):
    rng = random.Random(seed)
    found = {}
    while len(found) < count:
        s = State(3, 3)
        for _ in range(rng.randint(2, 6)):
            if s.outcome() is not None:
                break
            s = s.play(rng.choice(s.legal()))
        if s.outcome() is not None:
            continue
        optimal, value = optimal_moves(s)
        if len(optimal) == len(s.legal()):
            continue
        found[(s.board, s.player)] = (s, optimal, value)
    return list(found.values())


def wilson(hits, n):
    p = hits / n
    z = 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0, center - half), min(1, center + half)]


def run(items, agent, seed):
    rng = random.Random(seed)
    hits = 0
    seconds = []
    for s, optimal, _ in items:
        start = time.perf_counter()
        a = agent(s, rng)
        seconds.append(time.perf_counter() - start)
        hits += a in optimal
    return {
        "correct": hits,
        "total": len(items),
        "accuracy": hits / len(items),
        "wilson_95": wilson(hits, len(items)),
        "median_ms": 1000 * sorted(seconds)[len(seconds) // 2],
        "p95_ms": 1000 * sorted(seconds)[math.ceil(0.95 * len(seconds)) - 1],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=200)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--budgets", type=int, nargs="+", default=[8, 32, 128])
    p.add_argument(
        "--models",
        nargs="+",
        default=["experiments/smoke/initial.npz", "experiments/smoke/latest.npz"],
    )
    p.add_argument("--output", default="experiments/oracle.json")
    args = p.parse_args()
    if not 1 <= args.positions <= 500 or min(args.budgets) < 1:
        p.error("Require 1–500 positions and positive budgets")
    items = positions(args.positions, args.seed)
    result = {"config": vars(args), "results": []}

    def record(name, budget, agent):
        row = {"agent": name, "simulations": budget, **run(items, agent, args.seed + 1)}
        result["results"].append(row)
        print(json.dumps(row), flush=True)

    record("random", 0, lambda s, r: r.choice(s.legal()))
    for budget in args.budgets:
        record(
            "rollout_mcts",
            budget,
            lambda s, r: max(
                (pi := search(s, uniform_evaluator(r), budget)), key=pi.get
            ),
        )
    for path in args.models:
        model = Model.load(path)
        if model.size != 3:
            raise ValueError("Oracle benchmark requires 3x3 models")
        name = Path(path).stem
        record(
            name + "_policy",
            0,
            lambda s, r: max((p := model.evaluate(s)[0]), key=p.get),
        )
        for budget in args.budgets:
            record(
                name + "_puct",
                budget,
                lambda s, r: max((pi := search(s, model.evaluate, budget)), key=pi.get),
            )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
