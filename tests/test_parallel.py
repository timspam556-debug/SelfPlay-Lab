import unittest

import numpy as np

from selfplay.model import Model
from selfplay.parallel import SelfPlayPool


class ParallelTests(unittest.TestCase):
    def test_reproducible(self):
        seeds = [42, 43, 44, 45]
        model = Model(3)
        with SelfPlayPool(1) as pool:
            a = pool.generate(model, 3, 3, 8, seeds, "python")
        with SelfPlayPool(2) as pool:
            b = pool.generate(model, 3, 3, 8, seeds, "python")
        for x, y in zip(a, b):
            self.assertEqual(len(x), len(y))
            for u, v in zip(x, y):
                for i, j in zip(u, v):
                    np.testing.assert_array_equal(i, j)
