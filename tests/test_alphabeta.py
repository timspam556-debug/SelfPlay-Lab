import unittest

from selfplay.alphabeta import AlphaBeta
from selfplay.game import State


class AlphaBetaTests(unittest.TestCase):
    def test_win(self):
        s = State(3, 3)
        for a in [0, 3, 1, 4]:
            s = s.play(a)
        self.assertEqual(AlphaBeta().choose(s), 2)

    def test_block(self):
        s = State(3, 3)
        for a in [0, 4, 1]:
            s = s.play(a)
        self.assertEqual(AlphaBeta().choose(s), 2)

    def test_exact_small_board(self):
        from selfplay.benchmark import positions

        for s, optimal, _ in positions(12, 19):
            self.assertIn(AlphaBeta(depth=9, time_ms=1000).choose(s), optimal)
