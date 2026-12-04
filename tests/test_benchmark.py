import unittest
from selfplay.game import State
from selfplay.benchmark import solve,optimal_moves,positions,wilson
class OracleTests(unittest.TestCase):
    def test_start_draw(self):
        self.assertEqual(solve(State(3,3)),0)
    def test_immediate_win(self):
        s=State(3,3)
        for a in [0,3,1,4]: s=s.play(a)
        self.assertEqual(optimal_moves(s)[1],1)
        self.assertIn(2,optimal_moves(s)[0])
    def test_unique_block(self):
        s=State(3,3)
        for a in [0,4,1]: s=s.play(a)
        self.assertEqual(optimal_moves(s)[0],{2})
    def test_sampling(self):
        items=positions(20,42)
        self.assertEqual(items,positions(20,42))
        self.assertEqual(len({(s.board,s.player) for s,_,_ in items}),20)
        self.assertTrue(all(0<len(a)<len(s.legal()) for s,a,_ in items))
    def test_interval(self):
        lo,hi=wilson(50,100)
        self.assertLess(lo,.5)
        self.assertGreater(hi,.5)
