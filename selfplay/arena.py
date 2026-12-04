import random

from .game import State
from .search import search, uniform_evaluator


def play_game(first, second, size=5, k=4):
    s = State(size, k)
    while s.outcome() is None:
        s = s.play((first if s.player == 1 else second)(s))
    return s.outcome()


def arena(agent, opponent, games=20, size=5, k=4):
    if games < 2 or games % 2:
        raise ValueError("Use an even number of games")
    results = {"wins": 0, "draws": 0, "losses": 0}
    for i in range(games):
        sign = 1 if i % 2 == 0 else -1
        result = (
            play_game(agent, opponent, size, k)
            if sign == 1
            else play_game(opponent, agent, size, k)
        )
        results[{1: "wins", 0: "draws", -1: "losses"}[result * sign]] += 1
    return results


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--simulations", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--size", type=int, default=5)
    p.add_argument("--k", type=int, default=4)
    args = p.parse_args()
    rng = random.Random(args.seed)
    eval = uniform_evaluator(rng)

    def agent(s):
        pi = search(s, eval, args.simulations)
        return max(pi, key=pi.get)

    print(
        json.dumps(
            {
                "config": vars(args),
                "mcts_vs_random": arena(
                    agent,
                    lambda s: rng.choice(s.legal()),
                    args.games,
                    args.size,
                    args.k,
                ),
            },
            indent=2,
        )
    )
