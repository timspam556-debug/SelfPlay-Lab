"""Paired-opening batched arena for candidate checkpoint selection."""

import random

from .batched import batch_search
from .game import State


def compare(candidate, champion, size, k, budget, pairs, seed, search_fn=batch_search):
    if pairs < 1 or budget < 1:
        raise ValueError("Positive evaluation budgets required")
    rng = random.Random(seed)
    states = []
    signs = []
    for _ in range(pairs):
        s = State(size, k)
        for _ in range(2):
            if s.outcome() is None:
                s = s.play(rng.choice(s.legal()))
        states.extend([s, s])
        signs.extend([1, -1])
    while True:
        active = [i for i, s in enumerate(states) if s.outcome() is None]
        if not active:
            break
        for use_candidate, model in [(True, candidate), (False, champion)]:
            group = [
                i
                for i in active
                if states[i].outcome() is None
                and (states[i].player == signs[i]) == use_candidate
            ]
            if not group:
                continue
            policies = search_fn(
                [states[i] for i in group], model.evaluate_batch, budget
            )
            for i, p in zip(group, policies):
                states[i] = states[i].play(max(p, key=p.get))
    outcomes = [s.outcome() * sign for s, sign in zip(states, signs)]
    return {
        "wins": outcomes.count(1),
        "draws": outcomes.count(0),
        "losses": outcomes.count(-1),
        "score": sum((z + 1) / 2 for z in outcomes) / len(outcomes),
    }
