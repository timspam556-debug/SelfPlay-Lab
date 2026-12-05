import random
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from selfplay.checkpoint import restore_training, save_training

if torch is not None:
    from selfplay.devices import available, resolve_device
    from selfplay.torch_model import TorchModel
from selfplay.game import State


@unittest.skipIf(torch is None, "Optional torch dependency")
class DeviceTests(unittest.TestCase):
    def test_auto_and_explicit_failure(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch("selfplay.devices.xpu_available", return_value=False),
        ):
            self.assertEqual(str(resolve_device("auto")), "cpu")
            with self.assertRaisesRegex(ValueError, "XPU unavailable"):
                resolve_device("xpu")
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch("selfplay.devices.xpu_available", return_value=True),
        ):
            self.assertEqual(str(resolve_device("auto")), "xpu")

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            resolve_device("meta")

    def test_training_checkpoint_on_available_devices(self):
        torch.set_num_threads(1)
        devices = ["cpu"] + [d for d in ("cuda", "xpu") if available(d)]
        for device in devices:
            with self.subTest(device=device), tempfile.TemporaryDirectory() as tmp:
                model = TorchModel(3, 8, 1, device=device)
                x = np.zeros((4, 18), dtype=np.float32)
                mask = np.ones((4, 9), dtype=bool)
                policy = np.full((4, 9), 1 / 9, dtype=np.float32)
                self.assertTrue(np.isfinite(model.update(x, mask, policy, np.ones(4))))
                checkpoint = Path(tmp) / "training.pt"
                save_training(
                    checkpoint, model, None, deque(), random.Random(42), [], {}
                )
                expected_rng = torch.rand(4, device=device).cpu()
                resumed = TorchModel(3, 8, 1, device=device)
                restore_training(
                    checkpoint, resumed, None, deque(), random.Random(), {}
                )
                self.assertTrue(
                    torch.equal(expected_rng, torch.rand(4, device=device).cpu())
                )
                self.assertTrue(
                    np.isfinite(resumed.update(x, mask, policy, np.ones(4)))
                )
                path = Path(tmp) / "model.pt"
                resumed.save(path)
                cpu = TorchModel.load(path, device="cpu")
                a, av = resumed.evaluate(State(3, 3))
                b, bv = cpu.evaluate(State(3, 3))
                np.testing.assert_allclose(
                    list(a.values()), list(b.values()), atol=1e-4
                )
                self.assertAlmostEqual(av, bv, places=4)
