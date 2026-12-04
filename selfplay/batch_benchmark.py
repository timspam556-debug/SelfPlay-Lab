"""Measure game-generation throughput and tactical accuracy of CNN checkpoints."""

import argparse
import json
import random
import time
from pathlib import Path

from .batch_train import generate
from .batched import batch_search
from .benchmark import wilson
from .game import State
from .torch_model import TorchModel


def tactical_positions(size, k, count, seed):
    rng = random.Random(seed)
    found = {}
    attempts = 0
    while len(found) < count and attempts < 200000:
        attempts += 1
        s = State(size, k)
        for _ in range(rng.randint(2, min(size * size - 1, 18))):
            if s.outcome() is not None:
                break
            s = s.play(rng.choice(s.legal()))
        if s.outcome() is not None:
            continue
        wins = {a for a in s.legal() if s.play(a).outcome() == s.player}
        if wins:
            found[(s.board, s.player)] = (s, wins, "win")
        else:
            safe = {
                a
                for a in s.legal()
                if s.play(a).outcome() == 0
                or not any(
                    s.play(a).play(b).outcome() == -s.player for b in s.play(a).legal()
                )
            }
            if len(safe) == 1 and len(s.legal()) > 1:
                found[(s.board, s.player)] = (s, safe, "block")
    if len(found) < count:
        raise RuntimeError("Insufficient tactical positions")
    return list(found.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("initial")
    p.add_argument("trained")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--output", default="experiments/torch_benchmark.json")
    a = p.parse_args()
    models = [TorchModel.load(a.initial), TorchModel.load(a.trained)]
    states = tactical_positions(models[0].size, a.k, a.count, 891)
    results = []
    for name, model in zip(["initial", "trained"], models):
        for budget in [0, 8, 32, 128]:
            hits = 0
            sub = {"win": [0, 0], "block": [0, 0]}
            for i in range(0, len(states), 16):
                group = states[i : i + 16]
                positions = [s for s, _, _ in group]
                probs = (
                    batch_search(positions, model.evaluate_batch, budget)
                    if budget
                    else [p for p, v in model.evaluate_batch(positions)]
                )
                for pi, (_, correct, kind) in zip(probs, group):
                    hit = max(pi, key=pi.get) in correct
                    hits += hit
                    sub[kind][0] += hit
                    sub[kind][1] += 1
            results.append(
                {
                    "model": name,
                    "simulations": budget,
                    "accuracy": hits / len(states),
                    "correct": hits,
                    "total": len(states),
                    "wilson_95": wilson(hits, len(states)),
                    "by_type": sub,
                }
            )
    # Full generation, same game seeds and weights, different batch sizes.
    speed = []
    for b in [1, 4, 16]:
        model = models[1]
        seeds = list(range(16))
        start = time.perf_counter()
        games = []
        for i in range(0, len(seeds), b):
            games.extend(generate(model, model.size, a.k, 16, seeds[i : i + b]))
        secs = time.perf_counter() - start
        speed.append(
            {
                "game_batch": b,
                "games": len(games),
                "positions": sum(map(len, games)),
                "seconds": secs,
                "games_per_second": len(games) / secs,
            }
        )
    result = {"config": vars(a), "tactical": results, "throughput": speed}
    Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
