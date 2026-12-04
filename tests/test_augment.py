import random
import unittest

import numpy as np

from selfplay.augment import augment


class AugmentTests(unittest.TestCase):
    def test_alignment(self):
        x = np.zeros(18)
        x[0] = 1
        mask = np.ones(9, dtype=bool)
        mask[0] = False
        p = np.zeros(9)
        p[1] = 1
        for seed in range(20):
            a, m, t, z = augment(x, mask, p, 1, 3, random.Random(seed))
            self.assertEqual(np.argmax(a[:9]), np.argmin(m))
            self.assertTrue(m[np.argmax(t)])
            self.assertEqual(z, 1)
            self.assertEqual(t.sum(), 1)
