"""Independent paired-opening evaluation against checkpoints and rollout MCTS."""

import argparse
import json
import random
import time
from pathlib import Path

from .batched import batch_search
from .duel import load_model
from .gate import compare
from .native import NativeBatchSearch
from .search import uniform_evaluator


class Rollout:
    def __init__(self, seed):
        self.eval = uniform_evaluator(random.Random(seed))

    def evaluate_batch(self, states):
        return [self.eval(s) for s in states]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("candidate")
    p.add_argument("baseline")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--pairs", type=int, default=50)
    p.add_argument("--budgets", type=int, nargs="+", default=[16, 64, 128])
    p.add_argument("--seed", type=int, default=98321)
    p.add_argument("--backend", choices=["python", "native"], default="native")
    p.add_argument("--output", default="experiments/final_eval.json")
    a = p.parse_args()
    candidate = load_model(a.candidate)
    baseline = load_model(a.baseline)
    if candidate.size != baseline.size:
        raise ValueError("Checkpoint sizes differ")
    fn = NativeBatchSearch() if a.backend == "native" else batch_search
    rows = []
    for budget in a.budgets:
        for name, opponent in [("initial", baseline), ("rollout", Rollout(a.seed + 1))]:
            start = time.perf_counter()
            result = compare(
                candidate,
                opponent,
                candidate.size,
                a.k,
                budget,
                a.pairs,
                a.seed,
                search_fn=fn,
            )
            row = {
                "opponent": name,
                "budget": budget,
                "seconds": time.perf_counter() - start,
                **result,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    Path(a.output).write_text(
        json.dumps({"config": vars(a), "results": rows}, indent=2)
    )


if __name__ == "__main__":
    main()
