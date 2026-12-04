import unittest,random
from selfplay.native import NativeSearch
from selfplay.game import State
from selfplay.search import search,uniform_evaluator
from selfplay.model import Model

class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try: cls.native=NativeSearch()
        except FileNotFoundError: raise unittest.SkipTest("Optional native library not built")
    def test_parity(self):
        rng=random.Random(211)
        for size,k in [(3,3),(5,4),(9,5)]:
            model=Model(size)
            for _ in range(20):
                s=State(size,k)
                for i in range(rng.randrange(size*size)):
                    if s.outcome() is not None: break
                    s=s.play(rng.choice(s.legal()))
                if s.outcome() is not None: continue
                for budget in (8,32):
                    self.assertEqual(search(s,model.evaluate,budget),self.native(s,model.evaluate,budget))
    def test_rollout_parity(self):
        s=State(5,4)
        self.assertEqual(search(s,uniform_evaluator(random.Random(42)),64),
                         self.native(s,uniform_evaluator(random.Random(42)),64))
    def test_callback_error(self):
        def bad(s): raise RuntimeError("test")
        with self.assertRaisesRegex(RuntimeError,"test"): self.native(State(),bad,4)
    def test_invalid(self):
        with self.assertRaises(ValueError): self.native(State(),lambda s:({},float("nan")),4)
    def test_noise_parity(self):
        s=State(5,4)
        model=Model(5)
        self.assertEqual(search(s,model.evaluate,128,noise=(random.Random(4),.3,.25)),
                         self.native(s,model.evaluate,128,noise=(random.Random(4),.3,.25)))
