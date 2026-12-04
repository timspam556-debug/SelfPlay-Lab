import unittest

from selfplay.gate import compare
from selfplay.model import Model


class GateTests(unittest.TestCase):
    def test_identical(self):
        m = Model(3)
        r = compare(m, m, 3, 3, 8, 4, 19)
        self.assertEqual(r["score"], 0.5)
        self.assertEqual(r["wins"], r["losses"])
