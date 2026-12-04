import unittest
from selfplay.game import State
from selfplay.tournament import match
class TournamentTests(unittest.TestCase):
    def test_equal_agents(self):
        f=lambda s:s.legal()[0]
        r=match(f,f,[State(3,3).play(0).play(4),State(3,3).play(1).play(4)],42)
        self.assertEqual(r["score"],.5)
        self.assertEqual(r["paired_bootstrap_95"],[.5,.5])
