"""Compare identical batched CNN self-play workloads across search backends."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from .batch_train import generate
from .batched import batch_search
from .native import NativeBatchSearch
from .torch_model import TorchModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="experiments/torch_5x5/latest.pt")
    p.add_argument("--output", default="experiments/native_batch.json")
    a = p.parse_args()
    model = TorchModel.load(a.model)
    native = NativeBatchSearch()
    rows = []
    for batch in [4, 16, 32]:
        seeds = list(range(batch))
        times = {"python": [], "native": []}
        for i in range(3):
            results = {}
            funcs = [("python", batch_search), ("native", native)]
            if i % 2:
                funcs.reverse()
            for name, fn in funcs:
                start = time.perf_counter()
                results[name] = generate(model, model.size, 4, 32, seeds, search_fn=fn)
                times[name].append(time.perf_counter() - start)
            for g, h in zip(results["python"], results["native"]):
                assert len(g) == len(h)
                for x, y in zip(g, h):
                    for u, v in zip(x, y):
                        np.testing.assert_array_equal(u, v)
        med = {n: statistics.median(t) for n, t in times.items()}
        row = {
            "batch": batch,
            "seconds": med,
            "games_per_second": {n: batch / t for n, t in med.items()},
            "speedup": med["python"] / med["native"],
            "positions": sum(map(len, results["python"])),
        }
        rows.append(row)
        print(row, flush=True)
    Path(a.output).write_text(
        json.dumps({"config": vars(a), "results": rows}, indent=2)
    )


if __name__ == "__main__":
    main()
