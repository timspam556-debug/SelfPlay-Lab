"""Residual convolutional policy/value model; CPU, CUDA and XPU execution."""

import numpy as np
import torch
from torch import nn

from .devices import resolve_device
from .model import Model


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return torch.relu(x + self.layers(x))


class Network(nn.Module):
    def __init__(self, size, channels, blocks):
        super().__init__()
        self.size = size
        self.trunk = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            *[ResidualBlock(channels) for _ in range(blocks)],
        )
        self.policy = nn.Sequential(
            nn.Conv2d(channels, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * size * size, size * size),
        )
        self.value = nn.Sequential(
            nn.Conv2d(channels, 1, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(size * size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        h = self.trunk(x.reshape(-1, 2, self.size, self.size))
        return self.policy(h), self.value(h)


class TorchModel:
    encode = Model.encode

    def __init__(self, size, channels=32, blocks=3, seed=42, device="cpu"):
        self.size = size
        self.channels = channels
        self.blocks = blocks
        self.device = resolve_device(device)
        torch.manual_seed(seed)
        self.net = Network(size, channels, blocks).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=0.001, weight_decay=0.0001
        )

    def tensor(self, x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    def evaluate_batch(self, states):
        if not states:
            return []
        self.net.eval()
        with torch.inference_mode():
            x = self.tensor(np.stack([self.encode(s) for s in states]))
            mask = self.tensor(np.asarray([s.board for s in states]) == 0, torch.bool)
            logits, v = self.net(x)
            p = logits.masked_fill(~mask, -torch.inf).softmax(1).cpu().numpy()
            v = v[:, 0].cpu().numpy()
        return [
            ({a: float(p[i, a]) for a in s.legal()}, float(v[i]))
            for i, s in enumerate(states)
        ]

    def evaluate(self, s):
        return self.evaluate_batch([s])[0]

    def update(self, x, mask, target, z):
        self.net.train()
        logits, v = self.net(self.tensor(x))
        # Finite masked log probabilities avoid 0 * -inf in soft-target CE.
        logp = logits.masked_fill(~self.tensor(mask, torch.bool), -1e9).log_softmax(1)
        loss = (
            -(self.tensor(target) * logp).sum(1).mean()
            + ((v[:, 0] - self.tensor(z)) ** 2).mean()
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return float(loss.detach())

    def save(self, path):
        torch.save(
            {
                "size": self.size,
                "channels": self.channels,
                "blocks": self.blocks,
                "weights": self.net.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, map_location="cpu", weights_only=True)
        m = cls(data["size"], data["channels"], data["blocks"], device=device)
        m.net.load_state_dict(data["weights"])
        return m
