"""Small dependency-light policy/value network with explicit backpropagation."""

import numpy as np


class Model:
    def __init__(self, size, hidden=64, seed=42):
        self.size = size
        rng = np.random.default_rng(seed)
        n = size**2
        self.w = rng.normal(0, (2 / (2 * n)) ** 0.5, (2 * n, hidden))
        self.b = np.zeros(hidden)
        self.p = rng.normal(0, 0.1, (hidden, n))
        self.pb = np.zeros(n)
        self.v = rng.normal(0, 0.1, (hidden, 1))
        self.vb = np.zeros(1)

    def encode(self, s):
        b = np.asarray(s.board) * s.player
        return np.concatenate((b == 1, b == -1)).astype(float)

    def forward(self, x, mask):
        h = np.tanh(x @ self.w + self.b)
        logits = np.where(mask, h @ self.p + self.pb, -1e9)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = exp / exp.sum(axis=1, keepdims=True)
        v = np.tanh(h @ self.v + self.vb)
        return h, p, v

    def evaluate_batch(self, states):
        if not states:
            return []
        x = np.stack([self.encode(s) for s in states])
        mask = np.asarray([s.board for s in states]) == 0
        _, p, v = self.forward(x, mask)
        return [
            ({a: float(p[i, a]) for a in s.legal()}, float(v[i, 0]))
            for i, s in enumerate(states)
        ]

    def evaluate(self, s):
        return self.evaluate_batch([s])[0]

    def update(self, x, mask, target, z, lr=0.05):
        h, p, v = self.forward(x, mask)
        z = z.reshape(-1, 1)
        loss = -np.mean(
            np.sum(target * np.log(np.maximum(p, 1e-12)), axis=1)
        ) + np.mean((v - z) ** 2)
        dp = (p - target) / len(x)
        dv = 2 * (v - z) * (1 - v * v) / len(x)
        dh = (dp @ self.p.T + dv @ self.v.T) * (1 - h * h)
        for name, g in zip(
            ("w", "b", "p", "pb", "v", "vb"),
            (x.T @ dh, dh.sum(0), h.T @ dp, dp.sum(0), h.T @ dv, dv.sum(0)),
        ):
            setattr(self, name, getattr(self, name) - lr * g)
        return float(loss)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            m = cls(int(data["size"]))
            for key in ("w", "b", "p", "pb", "v", "vb"):
                setattr(m, key, data[key])
        return m
