import unittest
from selfplay.demo import analyze
from selfplay.model import Model
class DemoTests(unittest.TestCase):
    def test_analysis(self):
        result=analyze(Model(5),[12],8)
        self.assertEqual(result["board"][12],1)
        self.assertNotEqual(result["move"],12)
        self.assertAlmostEqual(sum(result["visits"].values()),1)
    def test_bad_history(self):
        with self.assertRaises(ValueError):analyze(Model(5),[12,12],8)
        with self.assertRaises(ValueError):analyze(Model(5),[],513)
