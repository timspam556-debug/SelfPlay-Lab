"""Reproducible AlphaZero-style self-play reference implementation."""

import argparse
import json
import random
from collections import deque
from pathlib import Path

import numpy as np

from .arena import arena
from .augment import augment
from .game import State
from .model import Model
from .search import search


def self_play(model, size, k, simulations, rng, search_fn=search):
    s = State(size, k)
    history = []
    while s.outcome() is None:
        pi = search_fn(s, model.evaluate, simulations, noise=(rng, 0.3, 0.25))
        target = np.zeros(size**2)
        for a, p in pi.items():
            target[a] = p
        history.append((model.encode(s), np.array(s.board) == 0, target, s.player))
        a = rng.choices(list(pi), weights=list(pi.values()))[0]
        s = s.play(a)
    return [(x, m, p, player * s.outcome()) for x, m, p, player in history]


def main():
    p = argparse.ArgumentParser()
    for name, default in [
        ("size", 3),
        ("k", 3),
        ("iterations", 8),
        ("games", 32),
        ("simulations", 32),
        ("seed", 42),
        ("updates", 80),
        ("batch", 64),
        ("capacity", 10000),
        ("eval-games", 40),
    ]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--output", default="runs/reference")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--backend", choices=["python", "native"], default="python")
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="0: legacy serial RNG; 1+: deterministic per-game seeds",
    )
    args = p.parse_args()
    if args.workers < 0:
        p.error("workers must be nonnegative")
    if (
        min(
            args.iterations,
            args.games,
            args.simulations,
            args.updates,
            args.batch,
            args.capacity,
        )
        < 1
    ):
        p.error("Positive training budgets required")
    search_fn = search
    if args.backend == "native":
        from .native import NativeSearch

        search_fn = NativeSearch()
    rng = random.Random(args.seed)
    model = Model(args.size, seed=args.seed)
    buffer = deque(maxlen=args.capacity)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    def evaluate(m):
        r = random.Random(args.seed + 1)
        return arena(
            lambda s: max(
                (pi := search_fn(s, m.evaluate, args.simulations)), key=pi.get
            ),
            lambda s: r.choice(s.legal()),
            args.eval_games,
            args.size,
            args.k,
        )

    records = [{"iteration": 0, "vs_random": evaluate(model)}]
    model.save(out / "initial.npz")
    from .parallel import SelfPlayPool

    with SelfPlayPool(max(1, args.workers)) as pool:
        for i in range(1, args.iterations + 1):
            if args.workers:
                seeds = [rng.getrandbits(64) for _ in range(args.games)]
                for game in pool.generate(
                    model, args.size, args.k, args.simulations, seeds, args.backend
                ):
                    buffer.extend(game)
            else:
                for _ in range(args.games):
                    buffer.extend(
                        self_play(
                            model, args.size, args.k, args.simulations, rng, search_fn
                        )
                    )
            losses = []
            for _ in range(args.updates):
                batch = rng.sample(list(buffer), min(args.batch, len(buffer)))
                if args.augment:
                    batch = [augment(*example, args.size, rng) for example in batch]
                x, m, t, z = map(np.asarray, zip(*batch))
                losses.append(model.update(x, m, t, z))
            record = {
                "iteration": i,
                "loss": float(np.mean(losses)),
                "buffer": len(buffer),
                "vs_random": evaluate(model),
            }
            records.append(record)
            print(json.dumps(record), flush=True)
            model.save(out / "latest.npz")
            (out / "metrics.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
