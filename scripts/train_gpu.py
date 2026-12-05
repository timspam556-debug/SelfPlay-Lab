"""Launch documented GPU training presets or a tiny CPU integration smoke."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfplay.devices import resolve_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=["5x5", "9x9", "smoke"], default="5x5")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume")
    p.add_argument("--iterations", type=int)
    p.add_argument(
        "--device", default=None, help="auto, cpu, cuda[:index], xpu[:index]"
    )
    a = p.parse_args()
    smoke = a.preset == "smoke"
    try:
        device = resolve_device(a.device or ("cpu" if smoke else "auto"))
    except (ValueError, RuntimeError) as error:
        p.error(str(error))
    if not smoke and device.type == "cpu" and a.device != "cpu":
        p.error(
            "No GPU available; install CUDA/XPU PyTorch or explicitly use --device cpu"
        )
    print(f"Device: {device}", flush=True)
    if device.type != "cpu":
        print(getattr(torch, device.type).get_device_name(device), flush=True)
    size, k = (9, 5) if a.preset == "9x9" else (5, 4)
    config = {
        "size": size,
        "k": k,
        "device": str(device),
        "iterations": a.iterations or (1 if smoke else 100),
        "games": 4 if smoke else 128,
        "simulations": 4 if smoke else 128,
        "updates": 2 if smoke else 150,
        "channels": 8 if smoke else 32,
        "blocks": 1 if smoke else 3,
        "game-batch": 4 if smoke else 64,
        "gate-pairs": 1 if smoke else 24,
        "temperature-moves": 6,
        "backend": "native",
        "output": a.output,
        "seed": a.seed,
    }
    if a.resume:
        config["resume"] = a.resume
    cmd = [sys.executable, "-m", "selfplay.batch_train"]
    for key, value in config.items():
        cmd.extend(["--" + key, str(value)])
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
