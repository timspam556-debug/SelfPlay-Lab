"""Calibrate single-position latency, then compare approximate matched budgets."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from .duel import load_model
from .evaluate import Rollout
from .game import State
from .gate import compare
from .native import NativeBatchSearch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="experiments/native_gated/best.pt")
    p.add_argument("--output", default="experiments/compute_eval.json")
    a = p.parse_args()
    model = load_model(a.model)
    native = NativeBatchSearch()
    rng = random.Random(832)
    states = []
    while len(states) < 24:
        s = State(5, 4)
        for _ in range(rng.randrange(2, 15)):
            if s.outcome() is not None:
                break
            s = s.play(rng.choice(s.legal()))
        if s.outcome() is None:
            states.append(s)
    budgets = [16, 32, 64, 128, 256, 512]
    timings = {}
    for name, agent in [("cnn", model), ("rollout", Rollout(81))]:
        timings[name] = {}
        for budget in budgets:
            durations = []
            for s in states:
                start = time.perf_counter()
                native([s], agent.evaluate_batch, budget)
                durations.append(1000 * (time.perf_counter() - start))
            timings[name][budget] = statistics.median(durations)
    target = timings["cnn"][64]
    matched = min(budgets, key=lambda b: abs(timings["rollout"][b] - target))

    # For actual decisions use the same single-root implementation as calibration.
    def individually(states, eval, budget):
        return [native([s], eval, budget)[0] for s in states]

    # compare() assumes a common budget; wrap baseline with its calibrated budget.
    rollout = Rollout(982)

    def mixed(states, eval, budget):
        actual = matched if getattr(eval, "__self__", None) is rollout else budget
        return individually(states, eval, actual)

    result = compare(model, rollout, 5, 4, 64, 30, 88234, search_fn=mixed)
    data = {
        "config": vars(a),
        "median_ms": timings,
        "cnn_budget": 64,
        "rollout_budget": matched,
        "cnn_median_ms": target,
        "rollout_median_ms": timings["rollout"][matched],
        "result": result,
        "note": "Approximate median-latency matching on calibration positions, not a hard time limit.",
    }
    Path(a.output).write_text(json.dumps(data, indent=2))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
