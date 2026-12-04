import unittest

from selfplay.duel import duel
from selfplay.model import Model


class DuelTests(unittest.TestCase):
    def test_identical(self):
        m = Model(3)
        result = duel(m, m, 3, 3, 4, 42)
        self.assertEqual(result["score"], 0.5)
        self.assertEqual(result["wins"], result["losses"])
