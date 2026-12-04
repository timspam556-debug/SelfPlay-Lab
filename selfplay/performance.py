"""Paired native/reference latency benchmark with deterministic workloads."""

import argparse
import json
import platform
import random
import statistics
import time
from pathlib import Path

from .game import State
from .model import Model
from .native import NativeSearch
from .search import search


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=30)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="experiments/native_performance.json")
    a = p.parse_args()
    if min(a.positions, a.repeats) < 1:
        p.error("Positive counts required")
    native = NativeSearch()
    rng = random.Random(2027)
    results = []
    for size, k in [(3, 3), (5, 4), (9, 5)]:
        model = Model(size)
        states = []
        while len(states) < a.positions:
            s = State(size, k)
            for _ in range(rng.randint(0, min(size * size - 1, 12))):
                if s.outcome() is not None:
                    break
                s = s.play(rng.choice(s.legal()))
            if s.outcome() is None:
                states.append(s)
        for budget in (32, 128):
            times = {"python": [], "native": []}
            for s in states:
                assert search(s, model.evaluate, budget) == native(
                    s, model.evaluate, budget
                )
            for i in range(a.repeats):
                for s in states:
                    order = [("python", search), ("native", native)]
                    if i % 2:
                        order.reverse()
                    for name, fn in order:
                        start = time.perf_counter_ns()
                        fn(s, model.evaluate, budget)
                        times[name].append((time.perf_counter_ns() - start) / 1e6)
            med = {name: statistics.median(t) for name, t in times.items()}
            row = {
                "size": size,
                "k": k,
                "simulations": budget,
                "measurements_per_backend": len(times["python"]),
                "median_ms": med,
                "speedup": med["python"] / med["native"],
            }
            results.append(row)
            print(json.dumps(row), flush=True)
    Path(a.output).write_text(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "config": vars(a),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
