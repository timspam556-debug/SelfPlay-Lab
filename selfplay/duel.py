"""Paired opening evaluation with cluster-bootstrap score intervals."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .game import State
from .model import Model
from .search import search


def duel(first, second, k, pairs, budget, seed):
    if first.size != second.size or pairs < 2 or budget < 1:
        raise ValueError("Incompatible models or evaluation budget")
    rng = random.Random(seed)
    scores = []
    totals = {"wins": 0, "draws": 0, "losses": 0}
    for _ in range(pairs):
        s = State(first.size, k)
        for _ in range(2):
            s = s.play(rng.choice(s.legal()))
        pair = []
        for sign in (1, -1):
            game = s
            while game.outcome() is None:
                model = first if game.player == sign else second
                pi = search(game, model.evaluate, budget)
                game = game.play(max(pi, key=pi.get))
            z = game.outcome() * sign
            totals[{1: "wins", 0: "draws", -1: "losses"}[z]] += 1
            pair.append((z + 1) / 2)
        scores.append(sum(pair) / 2)
    r = np.random.default_rng(seed)
    values = np.array(scores)
    resampled = values[r.integers(0, pairs, size=(10000, pairs))].mean(axis=1)
    return {
        **totals,
        "score": float(values.mean()),
        "paired_bootstrap_95": np.quantile(resampled, [0.025, 0.975]).tolist(),
    }


def load_model(path):
    if Path(path).suffix == ".pt":
        from .torch_model import TorchModel

        return TorchModel.load(path)
    return Model.load(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--budget", type=int, default=32)
    p.add_argument("--seed", type=int, default=913)
    p.add_argument("--output", default="experiments/duel.json")
    a = p.parse_args()
    result = {
        "config": vars(a),
        "results": duel(
            load_model(a.first), load_model(a.second), a.k, a.pairs, a.budget, a.seed
        ),
    }
    Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
