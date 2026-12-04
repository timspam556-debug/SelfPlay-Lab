import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None
from selfplay.batch_train import generate
from selfplay.game import State


@unittest.skipIf(torch is None, "Optional torch dependency")
class TorchTests(unittest.TestCase):
    def test_training_and_checkpoint(self):
        from selfplay.torch_model import TorchModel

        torch.set_num_threads(1)
        model = TorchModel(3, 8, 1)
        s = State(3, 3).play(0)
        x = np.stack([model.encode(s)] * 4)
        mask = np.stack([np.array(s.board) == 0] * 4)
        target = np.zeros((4, 9))
        target[:, 4] = 1
        z = np.ones(4)
        losses = [model.update(x, mask, target, z) for _ in range(30)]
        self.assertLess(losses[-1], losses[0])
        p, v = model.evaluate(s)
        self.assertNotIn(0, p)
        self.assertAlmostEqual(sum(p.values()), 1, places=6)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "model.pt"
            model.save(f)
            self.assertEqual(model.evaluate(s), TorchModel.load(f).evaluate(s))

    def test_selfplay(self):
        from selfplay.torch_model import TorchModel

        torch.set_num_threads(1)
        games = generate(TorchModel(3, 8, 1), 3, 3, 4, [1, 2])
        self.assertEqual(len(games), 2)
        for game in games:
            for x, m, p, z in game:
                self.assertAlmostEqual(p.sum(), 1)
                self.assertTrue(np.all(p[~m] == 0))
                self.assertIn(z, [-1, 0, 1])
