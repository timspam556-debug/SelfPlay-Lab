"""Independent-tree batched PUCT: one leaf per tree per simulation."""

import math

from .search import Edge, Node


def batch_search(states, evaluate_batch, simulations=128, c=1.5, noises=None):
    if simulations < 1 or any(s.outcome() is not None for s in states):
        raise ValueError("Positive budget and nonterminal states required")
    if not states:
        return []
    roots = [Node() for _ in states]

    def expand(nodes, positions):
        if not nodes:
            return []
        predictions = list(evaluate_batch(positions))
        if len(predictions) != len(nodes):
            raise ValueError("Evaluator batch size mismatch")
        values = []
        for node, s, (priors, v) in zip(nodes, positions, predictions):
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
            values.append(v)
        return values

    expand(roots, states)
    if noises is not None:
        if len(noises) != len(states):
            raise ValueError("Noise batch size mismatch")
        for root, noise in zip(roots, noises):
            if noise is None:
                continue
            rng, alpha, epsilon = noise
            samples = [rng.gammavariate(alpha, 1) for _ in root.edges]
            total = sum(samples)
            for e, x in zip(root.edges.values(), samples):
                e.prior = (1 - epsilon) * e.prior + epsilon * x / total
    for _ in range(simulations):
        paths = []
        pending = []
        leaves = []
        values = [None] * len(states)
        for i, (s, node) in enumerate(zip(states, roots)):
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
            paths.append(path)
            outcome = s.outcome()
            if outcome is None:
                pending.append(i)
                leaves.append((node, s))
            else:
                values[i] = outcome * s.player
        for i, v in zip(
            pending, expand([n for n, s in leaves], [s for n, s in leaves])
        ):
            values[i] = v
        for path, v in zip(paths, values):
            for e in reversed(path):
                v = -v
                e.n += 1
                e.w += v
    return [{a: e.n / simulations for a, e in root.edges.items()} for root in roots]
