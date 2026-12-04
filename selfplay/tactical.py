"""Optional rule-based safety layer; kept separate from learned policy."""

from .game import State


def forced_moves(state: State) -> list[int]:
    """Prefer immediate wins; otherwise restrict moves if a one-ply threat exists."""
    children = [(a, state.play(a)) for a in state.legal()]
    wins = [a for a, child in children if child.outcome() == state.player]
    if wins:
        return wins
    safe = []
    for a, child in children:
        if not any(child.play(b).outcome() == child.player for b in child.legal()):
            safe.append(a)
    if safe and len(safe) < len(children):
        return safe
    return []


def guarded_search(state, evaluate, simulations, search_fn):
    forced = forced_moves(state)
    if len(forced) == 1:
        return forced[0]
    pi = search_fn(state, evaluate, simulations)
    return max(forced or list(pi), key=pi.get)
