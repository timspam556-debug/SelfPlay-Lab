import random
import unittest

from selfplay.game import State
from selfplay.model import Model
from selfplay.native import NativeSearch
from selfplay.search import search, uniform_evaluator


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.native = NativeSearch()
        except FileNotFoundError:
            raise unittest.SkipTest("Optional native library not built")

    def test_parity(self):
        rng = random.Random(211)
        for size, k in [(3, 3), (5, 4), (9, 5)]:
            model = Model(size)
            for _ in range(20):
                s = State(size, k)
                for i in range(rng.randrange(size * size)):
                    if s.outcome() is not None:
                        break
                    s = s.play(rng.choice(s.legal()))
                if s.outcome() is not None:
                    continue
                for budget in (8, 32):
                    self.assertEqual(
                        search(s, model.evaluate, budget),
                        self.native(s, model.evaluate, budget),
                    )

    def test_rollout_parity(self):
        s = State(5, 4)
        self.assertEqual(
            search(s, uniform_evaluator(random.Random(42)), 64),
            self.native(s, uniform_evaluator(random.Random(42)), 64),
        )

    def test_timed_search(self):
        s = State(5, 4)
        model = Model(5)
        self.assertEqual(
            self.native(s, model.evaluate, 8),
            self.native(s, model.evaluate, 8, time_ms=10000),
        )
        policy = self.native(s, model.evaluate, 100000, time_ms=0.001)
        self.assertAlmostEqual(sum(policy.values()), 1)
        self.assertEqual(set(policy), set(s.legal()))
        with self.assertRaises(ValueError):
            self.native(s, model.evaluate, 8, time_ms=0)

    def test_callback_error(self):
        def bad(s):
            raise RuntimeError("test")

        with self.assertRaisesRegex(RuntimeError, "test"):
            self.native(State(), bad, 4)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.native(State(), lambda s: ({}, float("nan")), 4)

    def test_noise_parity(self):
        s = State(5, 4)
        model = Model(5)
        self.assertEqual(
            search(s, model.evaluate, 128, noise=(random.Random(4), 0.3, 0.25)),
            self.native(s, model.evaluate, 128, noise=(random.Random(4), 0.3, 0.25)),
        )

    def test_batch_parity(self):
        from selfplay.batched import batch_search
        from selfplay.native import NativeBatchSearch

        model = Model(5)
        states = [State(5, 4), State(5, 4).play(1), State(5, 4).play(13).play(7)]
        expected = batch_search(
            states,
            model.evaluate_batch,
            128,
            noises=[(random.Random(i), 0.3, 0.25) for i in range(3)],
        )
        actual = NativeBatchSearch()(
            states,
            model.evaluate_batch,
            128,
            noises=[(random.Random(i), 0.3, 0.25) for i in range(3)],
        )
        self.assertEqual(expected, actual)
