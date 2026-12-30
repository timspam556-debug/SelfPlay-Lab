"""Paired ablation of forcing-line evaluation. Run as python -m scripts.evaluate_threats."""

import argparse
import csv
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_paired import run
from selfplay.benchmark import optimal_moves
from selfplay.duel import load_model
from selfplay.game import State
from selfplay.native import NativeBatchSearch
from selfplay.tactical import ThreatEvaluator, forced_moves


class CountedModel:
    def __init__(self, model):
        self.model = model
        self.positions = 0

    def evaluate_batch(self, states):
        self.positions += len(states)
        return self.model.evaluate_batch(states)


def guarded(search):
    """Apply the same win/block shortcut to both agents before search."""

    def choose(states, evaluate_batch, budget):
        policies = [None] * len(states)
        pending = []
        for i, state in enumerate(states):
            moves = forced_moves(state)
            if moves:
                policies[i] = {moves[0]: 1.0}
            else:
                pending.append(i)
        searched = search([states[i] for i in pending], evaluate_batch, budget)
        for i, pi in zip(pending, searched, strict=True):
            policies[i] = pi
        return policies

    return choose


def quiet_positions():
    """Unique reachable boards, excluding forced roots and all-optimal ties."""
    stack = [State(3, 3)]
    seen = set()
    while stack:
        state = stack.pop()
        if state.board in seen or state.outcome() is not None:
            continue
        seen.add(state.board)
        actions = state.legal()
        stack.extend(state.play(a) for a in actions)
        if not forced_moves(state):
            optimal, _ = optimal_moves(state)
            if len(optimal) < len(actions):
                yield state, optimal


def oracle(model, search, budget, items):
    states = [s for s, _ in items]
    hits = []
    for agent in (model, ThreatEvaluator(model)):
        policies = search(states, agent.evaluate_batch, budget)
        hits.append(
            [
                max(pi, key=pi.get) in optimal
                for pi, (_, optimal) in zip(policies, items, strict=True)
            ]
        )
    both = sum(a and b for a, b in zip(*hits, strict=True))
    return dict(
        positions=len(states),
        both=both,
        root_only=sum(hits[0]) - both,
        threats_only=sum(hits[1]) - both,
        neither=len(states) - sum(map(sum, hits)) + both,
    )


def time_openings(model, search, budget, openings):
    """Measure whole batches on the same live roots, alternating execution order."""
    states = [s for s, _ in openings]
    agents = {"root": model, "threats": ThreatEvaluator(model)}
    for agent in agents.values():
        search(states, agent.evaluate_batch, budget)
    samples = []
    for i in range(6):
        order = list(agents) if i % 2 == 0 else list(reversed(agents))
        sample = {"first": order[0]}
        for name in order:
            start = time.perf_counter()
            search(states, agents[name].evaluate_batch, budget)
            sample[name] = round(1000 * (time.perf_counter() - start), 3)
        samples.append(sample)
    return samples


def arena(model, search, budget, output):
    board = State(5, 4)
    openings = [
        (board.play(a).play(b), [a, b])
        for a, b in itertools.permutations(board.legal(), 2)
    ]
    baseline = CountedModel(model)
    extended = CountedModel(model)
    start = time.perf_counter()
    result = run(
        ThreatEvaluator(extended), baseline, guarded(search), openings, budget, 42
    )
    seconds = time.perf_counter() - start
    games = result["games"]
    with (output / f"pairs-{budget}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["first", "second", "threats_as_x", "threats_as_o"])
        for i, (_, moves) in enumerate(openings):
            pair = games[2 * i : 2 * i + 2]
            writer.writerow([*moves, *(g["candidate_outcome"] for g in pair)])
    return dict(
        **{k: result[k] for k in ("pairs", "wins", "draws", "losses", "score")},
        root_network_positions=baseline.positions,
        threats_network_positions=extended.positions,
        arena_seconds=round(seconds, 3),
        opening_batch_ms=time_openings(model, search, budget, openings),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.budgets) < 1 or len(set(args.budgets)) != len(args.budgets):
        parser.error("budgets must be distinct and positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths = ["experiments/augmented/latest.npz", "experiments/windows_cpu/best.pt"]
    small, large = map(load_model, paths)
    search = NativeBatchSearch()
    items = list(quiet_positions())
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        checkpoints={
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths
        },
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        results=[],
    )
    for budget in args.budgets:
        row = dict(
            simulations=budget,
            oracle=oracle(small, search, budget, items),
            arena=arena(large, search, budget, args.output),
        )
        print(json.dumps(row), flush=True)
        report["results"].append(row)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
