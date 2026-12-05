"""Synchronized FP32 model and native self-play benchmark on identical workloads."""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .batch_train import generate
from .devices import resolve_device, synchronize
from .game import State
from .native import NativeBatchSearch
from .torch_model import TorchModel


def measure(fn, device, repeats):
    fn()  # Exclude first-use compilation/initialization.
    times = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        times.append(time.perf_counter() - start)
    return {"median_seconds": statistics.median(times), "seconds": times}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", default=["cpu", "xpu"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="runs/device_benchmark.json")
    a = p.parse_args()
    if a.repeats < 1:
        p.error("repeats must be positive")
    torch.set_num_threads(1)
    report = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "precision": "float32",
        "threads": 1,
        "size": 5,
        "channels": 16,
        "blocks": 2,
        "results": [],
    }
    search = NativeBatchSearch()
    for requested in a.devices:
        device = resolve_device(requested)
        model = TorchModel(5, 16, 2, seed=42, device=device)
        row = {"device": str(device)}
        if device.type != "cpu":
            row["name"] = getattr(torch, device.type).get_device_name(device)
        row["inference"] = {}
        for batch in (1, 16, 64):
            states = [State(5, 4)] * batch
            row["inference"][str(batch)] = measure(
                lambda: model.evaluate_batch(states), device, a.repeats
            )
        x = np.zeros((64, 50), dtype=np.float32)
        mask = np.ones((64, 25), dtype=bool)
        target = np.full((64, 25), 1 / 25, dtype=np.float32)
        row["update_batch64"] = measure(
            lambda: model.update(x, mask, target, np.ones(64)), device, a.repeats
        )
        model = TorchModel(5, 16, 2, seed=42, device=device)
        row["selfplay_16games_16simulations"] = measure(
            lambda: generate(model, 5, 4, 16, list(range(16)), 6, search),
            device,
            a.repeats,
        )
        report["results"].append(row)
        print(json.dumps(row), flush=True)
        path = Path(a.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
