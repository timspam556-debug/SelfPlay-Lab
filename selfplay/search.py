"""PUCT search; all edge values are from the parent player's perspective."""

import math
from dataclasses import dataclass, field


@dataclass
class Edge:
    prior: float
    n: int = 0
    w: float = 0.0
    child: object = None


@dataclass
class Node:
    edges: dict = field(default_factory=dict)
    expanded: bool = False


def rollout(state, rng):
    p = state.player
    while state.outcome() is None:
        state = state.play(rng.choice(state.legal()))
    return state.outcome() * p


def uniform_evaluator(rng):
    def evaluate(s):
        actions = s.legal()
        return {a: 1 / len(actions) for a in actions}, rollout(s, rng)

    return evaluate


def search(state, evaluate, simulations=128, c=1.5, noise=None):
    if simulations < 1 or state.outcome() is not None:
        raise ValueError("Search requires positive budget and nonterminal state")
    root = Node()

    def expand(node, s):
        priors, v = evaluate(s)
        actions = s.legal()
        weights = [float(priors.get(a, 0)) for a in actions]
        if (
            any(not math.isfinite(w) or w < 0 for w in weights)
            or not math.isfinite(v)
            or abs(v) > 1
        ):
            raise ValueError("Invalid evaluator output")
        total = sum(weights)
        node.edges = {
            a: Edge(w / total if total else 1 / len(actions))
            for a, w in zip(actions, weights)
        }
        node.expanded = True
        return v

    expand(root, state)
    if noise:
        rng, alpha, epsilon = noise
        samples = [rng.gammavariate(alpha, 1) for _ in root.edges]
        total = sum(samples)
        for e, x in zip(root.edges.values(), samples):
            e.prior = (1 - epsilon) * e.prior + epsilon * x / total
    for _ in range(simulations):
        s, node = state, root
        path = []
        while node.expanded and node.edges:
            scale = math.sqrt(1 + sum(e.n for e in node.edges.values()))
            a, e = max(
                node.edges.items(),
                key=lambda item: (
                    item[1].w / max(1, item[1].n)
                    + c * item[1].prior * scale / (1 + item[1].n),
                    -item[0],
                ),
            )
            path.append(e)
            s = s.play(a)
            if e.child is None:
                e.child = Node()
            node = e.child
        outcome = s.outcome()
        v = outcome * s.player if outcome is not None else expand(node, s)
        for e in reversed(path):
            v = -v
            e.n += 1
            e.w += v
    return {a: e.n / simulations for a, e in root.edges.items()}


def minimax(state, depth=3):
    def visit(s, d, alpha, beta):
        result = s.outcome()
        if result is not None:
            return result * s.player * 10000
        if d == 0:
            return 0
        best = -math.inf
        for a in s.legal():
            best = max(best, -visit(s.play(a), d - 1, -beta, -alpha))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    return max(
        state.legal(),
        key=lambda a: -visit(state.play(a), depth - 1, -math.inf, math.inf),
    )
