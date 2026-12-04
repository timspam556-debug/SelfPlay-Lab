"""Iterative deepening negamax with threat ordering and bounded transpositions."""

import math
import random
import time
from dataclasses import dataclass
from functools import lru_cache

MATE = 1_000_000


@lru_cache(maxsize=128)
def lines(size, k):
    return tuple(
        tuple((r + i * dr) * size + c + i * dc for i in range(k))
        for r in range(size)
        for c in range(size)
        for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1))
        if 0 <= r + (k - 1) * dr < size and 0 <= c + (k - 1) * dc < size
    )


def heuristic(state):
    score = 0
    for line in lines(state.size, state.k):
        mine = sum(state.board[i] == state.player for i in line)
        theirs = sum(state.board[i] == -state.player for i in line)
        if not theirs:
            score += 6**mine if mine else 0
        if not mine:
            score -= 6**theirs if theirs else 0
    return max(-MATE // 2, min(MATE // 2, score))


@dataclass
class Entry:
    depth: int
    value: int
    flag: str
    move: int


class Timeout(Exception):
    pass


class AlphaBeta:
    def __init__(self, depth=4, time_ms=100, table_size=100000):
        if depth < 1 or time_ms <= 0 or table_size < 1:
            raise ValueError("Invalid search limits")
        self.depth = depth
        self.time_ms = time_ms
        self.table_size = table_size

    def choose(self, state):
        actions = state.legal()
        if not actions:
            raise ValueError("Terminal position")
        deadline = time.perf_counter() + self.time_ms / 1000
        table = {}
        rng = random.Random(918)
        keys = [[rng.getrandbits(64) for _ in range(2)] for _ in state.board]
        turn = rng.getrandbits(64)
        root_hash = turn if state.player == -1 else 0
        for i, v in enumerate(state.board):
            if v:
                root_hash ^= keys[i][v == 1]

        def ordered(s, preferred):
            candidates = []
            for a in s.legal():
                child = s.play(a)
                score = MATE if child.outcome() == s.player else -heuristic(child)
                candidates.append((a == preferred, score, -a, a, child))
            return sorted(candidates, reverse=True)

        def visit(s, h, d, alpha, beta):
            if time.perf_counter() >= deadline:
                raise Timeout()
            outcome = s.outcome()
            if outcome is not None:
                return outcome * s.player * MATE, -1
            if d == 0:
                return heuristic(s), -1
            key = (h, s.board, s.player)
            entry = table.get(key)
            orig_alpha, orig_beta = alpha, beta
            if entry and entry.depth >= d:
                if entry.flag == "exact":
                    return entry.value, entry.move
                if entry.flag == "lower":
                    alpha = max(alpha, entry.value)
                else:
                    beta = min(beta, entry.value)
                if alpha >= beta:
                    return entry.value, entry.move
            best = -math.inf
            move = -1
            for _, _, _, a, child in ordered(s, entry.move if entry else -1):
                v, _ = visit(
                    child, h ^ keys[a][s.player == 1] ^ turn, d - 1, -beta, -alpha
                )
                v = -v
                if v > best:
                    best, move = v, a
                alpha = max(alpha, v)
                if alpha >= beta:
                    break
            if len(table) < self.table_size:
                table[key] = Entry(
                    d,
                    int(best),
                    "upper"
                    if best <= orig_alpha
                    else "lower"
                    if best >= orig_beta
                    else "exact",
                    move,
                )
            return int(best), move

        best = actions[0]
        for _, _, _, a, child in ordered(state, -1):
            best = a
            break
        for depth in range(1, self.depth + 1):
            try:
                _, move = visit(state, root_hash, depth, -MATE - 1, MATE + 1)
                if move >= 0:
                    best = move
            except Timeout:
                break
        return best
