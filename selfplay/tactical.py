"""Optional root guard and forcing-line evaluation for k-in-a-row search."""

from .alphabeta import lines
from .game import State


def _threats(state):
    """Return distinct winning squares for each side on a live board."""
    wins, blocks = set(), set()
    board = state.board
    for line in lines(state.size, state.k):
        # A sum of ±(k-1) means exactly one hole and k-1 identical stones.
        score = sum(board[i] for i in line) * state.player
        if abs(score) == state.k - 1:
            hole = next(i for i in line if not board[i])
            (wins if score > 0 else blocks).add(hole)
    return wins, blocks


def forced_moves(state: State) -> list[int]:
    """Prefer immediate wins; otherwise restrict moves if a one-ply threat exists."""
    if state.outcome() is not None:
        return []
    wins, blocks = _threats(state)
    if wins:
        return sorted(wins)
    if len(blocks) == 1 and state.board.count(0) > 1:
        return list(blocks)
    return []


def guarded_search(state, evaluate, simulations, search_fn):
    forced = forced_moves(state)
    if len(forced) == 1:
        return forced[0]
    pi = search_fn(state, evaluate, simulations)
    return max(forced or list(pi), key=pi.get)


def _resolve(state):
    """Return first-move prior, final state and optional value for its player."""
    prior = None
    while True:
        wins, blocks = _threats(state)
        if wins or len(blocks) > 1:
            # A win takes precedence even if the opponent has multiple threats.
            if prior is None:
                moves = wins or blocks
                prior = {a: 1 / len(moves) for a in sorted(moves)}
            return prior, state, 1.0 if wins else -1.0
        if not blocks:
            return prior, state, None
        move = blocks.pop()
        if prior is None:
            prior = {move: 1.0}
        state = state.play(move)
        outcome = state.outcome()
        if outcome is not None:
            return prior, state, outcome * state.player


class ThreatEvaluator:
    """Extend forced replies before calling a policy/value model at quiet leaves.

    The search still owns the tree and visit counts. A zero prior discourages
    a move but does not remove its edge from PUCT.
    """

    def __init__(self, model):
        self.model = model

    def evaluate(self, state):
        return self.evaluate_batch([state])[0]

    def evaluate_batch(self, states):
        results = [None] * len(states)
        quiet, pending = [], []
        for i, state in enumerate(states):
            if state.outcome() is not None:
                raise ValueError("Expected a nonterminal leaf")
            prior, leaf, value = _resolve(state)
            sign = state.player * leaf.player
            if value is not None:
                results[i] = prior, sign * value
            else:
                quiet.append(leaf)
                pending.append((i, prior, sign))
        if quiet:
            predictions = self.model.evaluate_batch(quiet)
            for (i, prior, sign), (policy, value) in zip(
                pending, predictions, strict=True
            ):
                results[i] = prior or policy, sign * value
        return results
