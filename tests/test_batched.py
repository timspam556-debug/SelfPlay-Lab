import random
import unittest

from selfplay.batched import batch_search
from selfplay.game import State
from selfplay.model import Model
from selfplay.search import search


class BatchTests(unittest.TestCase):
    def test_parity(self):
        model = Model(5)
        states = [State(5, 4), State(5, 4).play(12), State(5, 4).play(2).play(8)]
        expected = [
            search(s, model.evaluate, 64, noise=(random.Random(i), 0.3, 0.25))
            for i, s in enumerate(states)
        ]
        actual = batch_search(
            states,
            model.evaluate_batch,
            64,
            noises=[(random.Random(i), 0.3, 0.25) for i in range(len(states))],
        )
        self.assertEqual(expected, actual)

    def test_empty(self):
        self.assertEqual(batch_search([], None), [])
