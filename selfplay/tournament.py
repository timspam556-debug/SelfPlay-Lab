"""Paired-opening tournament with score intervals and decision latency statistics."""

import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .alphabeta import AlphaBeta
from .duel import load_model
from .game import State
from .native import NativeSearch
from .search import uniform_evaluator
from .tactical import ThreatEvaluator, forced_moves


def tournament_rules(paths, models, requested_k):
    """Resolve one ruleset shared by every checkpoint before playing a move."""
    size = models[0].size
    k = requested_k
    for path, model in zip(paths, models, strict=True):
        if model.size != size:
            raise ValueError(f"{path}: checkpoint board sizes differ")
        config = Path(path).with_name("config.json")
        try:
            metadata = json.loads(config.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if requested_k is None:
                raise ValueError(
                    f"{config} missing, specify --k for detached weights"
                ) from None
            continue
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read {config}: {exc}") from exc

        if not isinstance(metadata, dict) or type(metadata.get("size")) is not int:
            raise ValueError(f"{config}: expected an integer board size")
        if metadata["size"] != size:
            raise ValueError(f"{config}: size does not match checkpoint size {size}")
        trained_k = metadata.get("k")
        if type(trained_k) is not int or not 2 <= trained_k <= size:
            raise ValueError(f"{config}: expected an integer k in [2, {size}]")
        if k is not None and k != trained_k:
            raise ValueError(f"{config}: trained with k={trained_k}, expected k={k}")
        k = trained_k

    # Validate detached checkpoints against the same constraints as training.
    State(size, k)
    return size, k


def match(first, second, openings, seed):
    scores = []
    outcomes = []
    latencies = [[], []]
    for opening in openings:
        pair = []
        for sign in (1, -1):
            s = opening
            while s.outcome() is None:
                index = int(s.player != sign)
                agent = (first, second)[index]
                start = time.perf_counter()
                move = agent(s)
                latencies[index].append(1000 * (time.perf_counter() - start))
                s = s.play(move)
            z = s.outcome() * sign
            outcomes.append(z)
            pair.append((z + 1) / 2)
        scores.append(sum(pair) / 2)
    values = np.asarray(scores)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), (5000, len(values)))].mean(1)
    return {
        "wins": outcomes.count(1),
        "draws": outcomes.count(0),
        "losses": outcomes.count(-1),
        "score": float(values.mean()),
        "paired_bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "latency_ms": [
            dict(zip(("p50", "p95", "p99"), np.percentile(v, [50, 95, 99]).tolist()))
            for v in latencies
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["experiments/native_gated/best.pt"])
    p.add_argument(
        "--k",
        type=int,
        help="Line length for detached weights. Must match any training config.",
    )
    p.add_argument("--budget", type=int, default=64)
    p.add_argument(
        "--time-ms", type=float, help="Common soft wall-clock budget per move"
    )
    p.add_argument("--alpha-ms", type=float, default=25)
    p.add_argument(
        "--compare-threats",
        action="store_true",
        help="Duel one model against itself with leaf extensions on one side and a root guard on both",
    )
    p.add_argument("--pairs", type=int, default=12)
    p.add_argument("--seed", type=int, default=91283)
    p.add_argument("--output")
    a = p.parse_args()
    if a.output is None:
        a.output = (
            "experiments/threat_duel.json"
            if a.compare_threats
            else "experiments/tournament.json"
        )
    if a.compare_threats and len(a.models) != 1:
        p.error("--compare-threats requires one checkpoint")
    if a.pairs < 1 or (
        a.time_ms is not None and (not math.isfinite(a.time_ms) or a.time_ms <= 0)
    ):
        p.error("Positive pairs and time budget required")
    rng = random.Random(a.seed)
    models = [load_model(path) for path in a.models]
    try:
        size, k = tournament_rules(a.models, models, a.k)
    except ValueError as exc:
        p.error(str(exc))
    a.size, a.k = size, k
    native = NativeSearch()
    openings = []
    for _ in range(a.pairs):
        s = State(size, k)
        for _ in range(2):
            s = s.play(rng.choice(s.legal()))
        openings.append(s)

    def search_agent(evaluate):
        def choose(s):
            if a.compare_threats:
                moves = forced_moves(s)
                if moves:
                    return moves[0]
            pi = native(
                s,
                evaluate,
                a.budget if a.time_ms is None else 2**31 - 2,
                time_ms=a.time_ms,
            )
            return max(pi, key=pi.get)

        return choose

    if a.compare_threats:
        model = models[0]
        agents = {
            "threats": search_agent(ThreatEvaluator(model).evaluate),
            "root_guard": search_agent(model.evaluate),
        }
        # Warm up both evaluators outside the timed tournament.
        for agent in agents.values():
            agent(State(size, k))
    else:
        agents = {f"cnn_{i}": search_agent(m.evaluate) for i, m in enumerate(models)}
        agents["rollout"] = search_agent(uniform_evaluator(random.Random(a.seed + 1)))
        agents["alpha_beta"] = AlphaBeta(
            depth=8, time_ms=a.time_ms if a.time_ms is not None else a.alpha_ms
        ).choose
    rows = []
    for (n, f), (m, g) in itertools.combinations(agents.items(), 2):
        row = {"first": n, "second": m, **match(f, g, openings, a.seed)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"config": vars(a), "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
