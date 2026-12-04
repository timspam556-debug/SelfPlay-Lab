import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from selfplay.game import State
from selfplay.model import Model
from selfplay.train import self_play


class LearningTests(unittest.TestCase):
    def test_fit(self):
        m = Model(3)
        s = State(3, 3).play(0)
        x = m.encode(s)[None, :]
        mask = np.array(s.board)[None, :] == 0
        t = np.zeros((1, 9))
        t[0, 4] = 1
        z = np.array([1])
        before = m.update(x, mask, t, z)
        for _ in range(50):
            after = m.update(x, mask, t, z)
        self.assertLess(after, before)
        p, v = m.evaluate(s)
        self.assertNotIn(0, p)
        self.assertGreater(p[4], 0.8)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "model.npz"
            m.save(f)
            self.assertEqual(m.evaluate(s), Model.load(f).evaluate(s))

    def test_selfplay(self):
        data = self_play(Model(3), 3, 3, 8, random.Random(42))
        self.assertTrue(data)
        for x, mask, p, z in data:
            self.assertAlmostEqual(p.sum(), 1)
            self.assertTrue(np.all(p[~mask] == 0))
            self.assertIn(z, (-1, 0, 1))
        for a, b in zip(data, data[1:]):
            self.assertEqual(a[3], -b[3])
