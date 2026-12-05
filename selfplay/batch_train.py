"""Train policy/value networks with independent games and batched leaf evaluation."""

import argparse
import copy
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np

from .augment import augment
from .batched import batch_search
from .game import State
from .model import Model


def generate(
    model, size, k, budget, seeds, temperature_moves=None, search_fn=batch_search
):
    rng = [random.Random(s) for s in seeds]
    states = [State(size, k) for _ in seeds]
    history = [[] for _ in seeds]
    active = list(range(len(seeds)))
    while active:
        policies = search_fn(
            [states[i] for i in active],
            model.evaluate_batch,
            budget,
            noises=[(rng[i], 0.3, 0.25) for i in active],
        )
        for i, pi in zip(active, policies):
            s = states[i]
            t = np.zeros(size**2)
            for a, p in pi.items():
                t[a] = p
            history[i].append((model.encode(s), np.array(s.board) == 0, t, s.player))
            move = (
                max(pi, key=pi.get)
                if temperature_moves is not None and len(history[i]) > temperature_moves
                else rng[i].choices(list(pi), weights=list(pi.values()))[0]
            )
            states[i] = s.play(move)
        active = [i for i in active if states[i].outcome() is None]
    return [
        [(x, m, p, z * states[i].outcome()) for x, m, p, z in h]
        for i, h in enumerate(history)
    ]


def main():
    p = argparse.ArgumentParser()
    for name, default in [
        ("size", 5),
        ("k", 4),
        ("iterations", 8),
        ("games", 32),
        ("simulations", 32),
        ("seed", 42),
        ("updates", 50),
        ("batch", 64),
        ("game-batch", 8),
        ("channels", 32),
        ("blocks", 3),
    ]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--model", choices=["numpy", "torch"], default="torch")
    p.add_argument(
        "--device", default="cpu", help="cpu, cuda[:index], xpu[:index], auto"
    )
    p.add_argument("--output", default="runs/batched")
    p.add_argument("--temperature-moves", type=int, default=None)
    p.add_argument("--gate-pairs", type=int, default=0)
    p.add_argument("--gate-threshold", type=float, default=0.55)
    p.add_argument("--backend", choices=["python", "native"], default="python")
    p.add_argument(
        "--search-budgets",
        type=int,
        nargs="+",
        default=None,
        help="Cycle self-play budgets across batches; gate uses --simulations",
    )
    p.add_argument("--resume", default=None, help="Resume a PyTorch training state")
    a = p.parse_args()
    if a.search_budgets and min(a.search_budgets) < 1:
        p.error("Positive search budgets required")
    if a.resume and a.model != "torch":
        p.error("Resume requires PyTorch")
    search_fn = batch_search
    if a.backend == "native":
        from .native import NativeBatchSearch

        search_fn = NativeBatchSearch()
    if a.gate_pairs < 0 or not 0.5 <= a.gate_threshold <= 1:
        p.error("Invalid gate settings")
    if (
        min(
            a.iterations,
            a.games,
            a.simulations,
            a.updates,
            a.batch,
            a.game_batch,
            a.channels,
            a.blocks,
        )
        < 1
    ):
        p.error("Positive budgets required")
    if a.model == "torch":
        from .devices import resolve_device
        from .torch_model import TorchModel

        try:
            a.device = str(resolve_device(a.device))
        except (ValueError, RuntimeError) as error:
            p.error(str(error))
        model = TorchModel(a.size, a.channels, a.blocks, a.seed, a.device)
        ext = "pt"
    else:
        model = Model(a.size, seed=a.seed)
        ext = "npz"
    rng = random.Random(a.seed)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    if not a.resume:
        model.save(out / f"initial.{ext}")
    champion = copy.deepcopy(model) if a.gate_pairs else None
    if champion is not None and not a.resume:
        champion.save(out / f"best.{ext}")
    buffer = deque(maxlen=30000)
    records = []
    if a.model == "torch":
        from .checkpoint import restore_training, save_training

        if a.resume:
            records = restore_training(a.resume, model, champion, buffer, rng, vars(a))
            if champion is not None:
                champion.save(out / f"best.{ext}")
    for i in range(len(records) + 1, a.iterations + 1):
        start = time.perf_counter()
        seeds = [rng.getrandbits(64) for _ in range(a.games)]
        positions = 0
        search_work = 0
        for j in range(0, a.games, a.game_batch):
            budgets = a.search_budgets or [a.simulations]
            budget = budgets[
                (
                    (i - 1) * ((a.games + a.game_batch - 1) // a.game_batch)
                    + j // a.game_batch
                )
                % len(budgets)
            ]
            for game in generate(
                champion if champion is not None else model,
                a.size,
                a.k,
                budget,
                seeds[j : j + a.game_batch],
                a.temperature_moves,
                search_fn,
            ):
                buffer.extend(game)
                positions += len(game)
                search_work += len(game) * budget
        elapsed = time.perf_counter() - start
        losses = []
        for _ in range(a.updates):
            samples = rng.sample(list(buffer), min(a.batch, len(buffer)))
            x, m, t, z = map(
                np.asarray, zip(*[augment(*e, a.size, rng) for e in samples])
            )
            losses.append(model.update(x, m, t, z))
        row = {
            "iteration": i,
            "loss": float(np.mean(losses)),
            "buffer": len(buffer),
            "selfplay_seconds": elapsed,
            "games_per_second": a.games / elapsed,
            "positions_generated": positions,
            "search_simulations": search_work,
        }
        if champion is not None:
            from .gate import compare

            match = compare(
                model,
                champion,
                a.size,
                a.k,
                a.simulations,
                a.gate_pairs,
                a.seed + 10000 + i,
                search_fn=search_fn,
            )
            row["gate"] = match
            row["promoted"] = match["score"] >= a.gate_threshold
            if row["promoted"]:
                champion = copy.deepcopy(model)
                champion.save(out / f"best.{ext}")
        records.append(row)
        print(json.dumps(row), flush=True)
        model.save(out / f"latest.{ext}")
        (out / "metrics.json").write_text(json.dumps(records, indent=2))
        if a.model == "torch":
            save_training(
                out / "training.pt", model, champion, buffer, rng, records, vars(a)
            )


if __name__ == "__main__":
    main()
