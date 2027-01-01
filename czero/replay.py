"""Fixed-size ring buffer of self-play samples (float16 storage)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .core import BASE, PLAYERS, Spec


class Replay:
    def __init__(self, capacity: int, spec: Spec = BASE):
        self.cap, self.spec = int(capacity), spec
        self.data = dict(x=np.zeros((self.cap, spec.enc_len), np.float16), pi=np.zeros((self.cap, spec.n_actions), np.float16),
                         z=np.zeros((self.cap, PLAYERS), np.float32))
        self.size = self.ptr = 0

    def add(self, x, pi, z) -> None:
        k = min(len(x), self.cap)
        at = (self.ptr + np.arange(k)) % self.cap
        for name, new in dict(x=x, pi=pi, z=z).items():
            self.data[name][at] = new[len(new) - k:]
        self.ptr = (self.ptr + k) % self.cap
        self.size = min(self.cap, self.size + k)

    def sample(self, bs: int, rng: np.random.Generator):
        i = rng.integers(0, self.size, bs)
        return tuple(self.data[k][i].astype(np.float32) for k in ("x", "pi", "z"))

    def save(self, d: Path) -> None:
        """Written next to the old copy, then swapped in, so stopping halfway can't spoil it."""
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "buffer.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, ptr=self.ptr, **{k: v[:self.size] for k, v in self.data.items()})
        tmp.replace(d / "buffer.npz")

    def load(self, d: Path) -> bool:
        f = Path(d) / "buffer.npz"
        if not f.exists():
            return False
        with np.load(f) as z:
            x, pi, v = z["x"], z["pi"], z["z"]
            if x.shape[1] != self.spec.enc_len or pi.shape[1] != self.spec.n_actions:
                return False
            order = (int(z["ptr"]) + np.arange(len(x))) % max(len(x), 1)  # oldest first
            x, pi, v = x[order], pi[order], v[order]
        self.size = self.ptr = 0
        self.add(x, pi, v)
        return True
