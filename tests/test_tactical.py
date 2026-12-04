import unittest

from selfplay.game import State
from selfplay.tactical import forced_moves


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
