"""A linear conditional association with bounded, optional consolidation."""

import hashlib
import numpy as np

ARMS = ("global", "instant", "ema", "votes", "distinct")
N, CAP = 5, 8
EYE = np.eye(N)


class Memory:
    def __init__(self, arm="distinct"):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        # One-hot interaction of light and semantic code, followed by a linear readout.
        self.w = np.stack([EYE, EYE])
        self.pending = np.zeros((2, N, CAP), dtype=[("key", "<u8"), ("target", "u1")])
        self.size = np.zeros((2, N), dtype="u1")

    def learn(self, light, code, text, terminal_code):
        j = 0 if self.arm == "global" else light
        row = self.w[j, code]
        if self.arm in ("global", "instant", "ema"):
            eta = 0.2 if self.arm == "ema" else 1.0
            row += eta * (EYE[terminal_code] - row)
            return
        key = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
        buf = self.pending[j, code]
        n = int(self.size[j, code])
        if self.arm == "distinct" and key in buf["key"][:n]:
            return
        if n == CAP:
            buf[:-1] = buf[1:].copy()
            n -= 1
        buf[n] = key, terminal_code
        n += 1
        self.size[j, code] = n
        counts = np.bincount(buf["target"][:n], minlength=N)
        runner, top = sorted(counts)[-2:]
        if top >= 3 and top - runner >= 2:
            # Mean one-hot target is the squared-error optimum on this buffered row.
            row[:] = counts / n

    def read(self, light, code):
        if light is None:
            a, b = (self.read(j, code) for j in (0, 1))
            return a if a == b else None
        return int(self.w[0 if self.arm == "global" else light, code].argmax())

    def save(self, path):
        np.savez(path, arm=self.arm, w=self.w, pending=self.pending, size=self.size)

    @classmethod
    def load(cls, path, weights_only=False):
        with np.load(path, allow_pickle=False) as z:
            obj = cls(str(z["arm"]))
            obj.w[:] = z["w"]
            if not weights_only:
                obj.pending[:] = z["pending"]
                obj.size[:] = z["size"]
            return obj
