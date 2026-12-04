import unittest
from selfplay.model import Model
from selfplay.gate import compare
class GateTests(unittest.TestCase):
    def test_identical(self):
        m=Model(3)
        r=compare(m,m,3,3,8,4,19)
        self.assertEqual(r["score"],.5)
        self.assertEqual(r["wins"],r["losses"])
