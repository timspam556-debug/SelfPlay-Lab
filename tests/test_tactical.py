import unittest

from selfplay.batched import batch_search
from selfplay.benchmark import optimal_moves
from selfplay.game import State
from selfplay.model import Model
from selfplay.native import NativeBatchSearch
from selfplay.search import search
from selfplay.tactical import ThreatEvaluator, forced_moves


def position(*moves):
    s = State(3, 3)
    for move in moves:
        s = s.play(move)
    return s


def reference_guard(state):
    """Original move-and-reply enumeration, independent of line detection."""
    children = [(a, state.play(a)) for a in state.legal()]
    wins = [a for a, child in children if child.outcome() == state.player]
    if wins:
        return wins
    safe = [
        a
        for a, child in children
        if not any(child.play(b).outcome() == child.player for b in child.legal())
    ]
    return safe if len(safe) < len(children) else []


class TacticalTests(unittest.TestCase):
    def test_win(self):
        s = State(3, 3)
        for a in [0, 3, 1, 4]:
            s = s.play(a)
        self.assertEqual(forced_moves(s), [2])

    def test_block(self):
        s = State(3, 3)
        for a in [0, 4, 1]:
            s = s.play(a)
        self.assertEqual(forced_moves(s), [2])

    def test_solved_leaves_skip_inference(self):
        evaluator = ThreatEvaluator(None)
        win = position(0, 3, 1, 4)
        loss = position(0, 1, 3, 2, 4)
        self.assertEqual(evaluator.evaluate(win), ({2: 1.0}, 1.0))
        pi, value = evaluator.evaluate(loss)
        self.assertEqual(set(pi), {5, 6, 8})
        self.assertEqual(value, -1.0)
        self.assertEqual(evaluator.evaluate_batch([]), [])
        with self.assertRaises(ValueError):
            evaluator.evaluate(win.play(2))

    def test_mixed_batch_order_and_sign(self):
        class Spy:
            def evaluate_batch(self, states):
                self.states = states
                return [({4: 1.0}, 0.25), ({0: 1.0}, 0.5), ({7: 1.0}, 0.75)]

        model = Spy()
        odd = position(0, 3, 1)
        even = position(0, 4, 1)
        solved = position(0, 3, 1, 4)
        result = ThreatEvaluator(model).evaluate_batch([odd, solved, position(), even])
        self.assertEqual(
            model.states,
            [odd.play(2), position(), position(0, 4, 1, 2, 6, 3, 5)],
        )
        self.assertEqual(
            result,
            [({2: 1.0}, -0.25), ({2: 1.0}, 1.0), ({0: 1.0}, 0.5), ({2: 1.0}, 0.75)],
        )

    def test_all_live_boards_against_minimax(self):
        class Oracle:
            def evaluate_batch(self, states):
                for state in states:
                    moves, value = optimal_moves(state)
                    yield {a: 1 / len(moves) for a in moves}, value

        evaluator = ThreatEvaluator(Oracle())
        seen = set()
        stack = [position()]
        while stack:
            state = stack.pop()
            if state.board in seen or state.outcome() is not None:
                continue
            seen.add(state.board)
            self.assertEqual(forced_moves(state), reference_guard(state), state)
            pi, value = evaluator.evaluate(state)
            optimal, expected = optimal_moves(state)
            self.assertEqual(value, expected, state)
            self.assertTrue(set(pi) <= optimal, state)
            self.assertAlmostEqual(sum(pi.values()), 1)
            stack.extend(state.play(a) for a in state.legal())
        self.assertEqual(len(seen), 4520)

    def test_native_batch_parity(self):
        try:
            native = NativeBatchSearch()
        except FileNotFoundError:
            self.skipTest("Optional native library not built")
        evaluator = ThreatEvaluator(Model(3))
        states = [position(), position(0, 4, 1), position(0, 3, 1, 4)]
        expected = [search(s, evaluator.evaluate, 16) for s in states]
        self.assertEqual(batch_search(states, evaluator.evaluate_batch, 16), expected)
        self.assertEqual(native(states, evaluator.evaluate_batch, 16), expected)
