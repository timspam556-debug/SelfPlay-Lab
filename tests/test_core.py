import random
import unittest

from selfplay.arena import arena
from selfplay.game import State
from selfplay.search import minimax, search, uniform_evaluator


class Tests(unittest.TestCase):
    def test_win(self):
        s = State(3, 3)
        for a in [0, 3, 1, 4, 2]:
            s = s.play(a)
        self.assertEqual(s.outcome(), 1)
        self.assertEqual(s.legal(), [])
        with self.assertRaises(ValueError):
            s.play(5)

    def test_draw(self):
        s = State(3, 3)
        for a in [0, 1, 2, 4, 3, 5, 7, 6, 8]:
            s = s.play(a)
        self.assertEqual(s.outcome(), 0)

    def test_tactic(self):
        s = State(3, 3)
        for a in [0, 3, 1, 4]:
            s = s.play(a)
        pi = search(s, uniform_evaluator(random.Random(2)), 128)
        self.assertAlmostEqual(sum(pi.values()), 1)
        self.assertEqual(max(pi, key=pi.get), 2)
        self.assertEqual(minimax(s), 2)

    def test_arena(self):
        self.assertEqual(sum(arena(minimax, minimax, 2, 3, 3).values()), 2)


if __name__ == "__main__":
    unittest.main()


class ValidationTests(unittest.TestCase):
    def test_malformed_states(self):
        for kwargs in [
            {"board": (0,)},
            {"player": 0},
            {"last": 999},
            {"board": [0] * 25},
            {"board": (1,) * 25},
            {"last": 0},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                State(**kwargs)

    def test_noninteger_move(self):
        with self.assertRaises(ValueError):
            State().play(True)
