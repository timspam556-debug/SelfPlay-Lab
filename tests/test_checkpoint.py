import random
import tempfile
import unittest
from collections import deque
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Optional torch dependency")
class CheckpointTests(unittest.TestCase):
    def test_resume(self):
        from selfplay.checkpoint import restore_training, save_training
        from selfplay.torch_model import TorchModel

        torch.set_num_threads(1)
        model = TorchModel(3, 8, 1)
        rng = random.Random(42)
        x = np.zeros((4, 18))
        mask = np.ones((4, 9), dtype=bool)
        policy = np.ones((4, 9)) / 9
        z = np.ones(4)
        model.update(x, mask, policy, z)
        replay = deque([(x[0], mask[0], policy[0], 1)], maxlen=10)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.pt"
            save_training(
                path, model, None, replay, rng, [{"iteration": 1}], {"seed": 42}
            )
            expected = rng.random()
            model.update(x, mask, policy, z)
            resumed = TorchModel(3, 8, 1)
            new_rng = random.Random(9)
            new_replay = deque(maxlen=10)
            records = restore_training(
                path, resumed, None, new_replay, new_rng, {"seed": 42}
            )
            self.assertEqual(records, [{"iteration": 1}])
            self.assertEqual(new_rng.random(), expected)
            self.assertEqual(len(new_replay), 1)
            resumed.update(x, mask, policy, z)
            self.assertTrue(
                all(
                    torch.equal(v, resumed.net.state_dict()[k])
                    for k, v in model.net.state_dict().items()
                )
            )
