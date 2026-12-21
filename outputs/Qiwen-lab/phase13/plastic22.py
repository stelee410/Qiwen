"""A fixed-size, shared update in the last MoE layer. No lookup by task or prompt."""

import hashlib
import json
import time

import mlx.core as mx
import numpy as np
from bench import REV
from compact21 import Compact
from discover import generate

from dataset22 import WORK, digest

ZERO = np.zeros((256, 512), dtype=np.float32)


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


class Delta:
    """Apply (W_e + unit_vector @ a_e.T) to the same input as the native down_proj."""

    def __init__(self, m):
        self.base = m.patch.op
        self.pager = m.layer.mlp.switch_mlp
        self.b = mx.array(m.direction / np.linalg.norm(m.direction))
        self.a = None

    def __call__(self, x, indices, *args, **kw):
        y = self.base(x, indices, *args, **kw)
        if self.a is None:
            return y
        # The pager may have evicted and re-used a slot immediately before this call.
        # indices may be sorted by SwitchGLU. Look up each original ID in that same order.
        mapping = np.zeros(self.pager.slots.capacity, np.int32)
        for e, slot in self.pager.slots.lru.items():
            mapping[slot] = e
        original = mx.array(mapping)[indices.reshape(-1)]
        scalars = (x.reshape(-1, 512).astype(mx.float32) * self.a[original]).sum(
            axis=-1
        )
        update = scalars[:, None] * self.b
        return (y + update.reshape(y.shape)).astype(y.dtype)


class Brain(Compact):
    def __init__(self):
        super().__init__()
        self.delta = Delta(self)
        self.patch.op = self.delta

    def use(self, a):
        if a.shape != ZERO.shape or a.dtype != ZERO.dtype or not np.isfinite(a).all():
            raise ValueError("invalid weights")
        self.prefix = None
        self.delta.a = mx.array(a) if a.any() else None

    def full(self, rows):
        return [self.probe(r["question"], r["q"])["pair"].tolist() for r in rows]

    def repeat(self, tails):
        return [self.replay(t).tolist() for t in tails]

    def speed(self):
        ticks = []
        text = generate(
            self,
            [
                {
                    "role": "user",
                    "content": "请写一篇至少五百字的短文，介绍山林中的四季如何交替。",
                }
            ],
            48,
            lambda _: ticks.append(time.monotonic()),
        )
        return {
            "tokens": len(ticks),
            "tps": (len(ticks) - 1) / (ticks[-1] - ticks[0])
            if len(ticks) > 1
            else None,
            "text": text,
        }


def load_signals(rows):
    out = {}
    for split in ["train", "dev", "guard_dev", "transfer", "guard"]:
        with np.load(WORK / (split + ".npz"), allow_pickle=False) as f:
            if f["sha"].item() != digest(rows) or f["rev"].item() != REV:
                raise ValueError("stale data")
            out[split] = {k: f[k] for k in f.files}
    return out


def fit(z, indices, y):
    """Dual ridge. Block by expert to avoid constructing a dense n x 131072 design."""
    n = len(indices)
    if not 0 < n <= 200 or n != len(y):
        raise ValueError("teaching budget")
    ids = z["ids"][indices]
    x = z["x"][indices].astype("d") * z["p"][indices, :, None].astype("d")
    d = z["direction"].astype("d")
    u = z["u"][indices].astype("d")
    target = (
        (2 * np.asarray(y, dtype="d") - 1) * 5 * np.sqrt((u * u).mean(axis=1) + 1e-6)
        - u @ d
    ) / np.linalg.norm(d)
    gram = np.zeros((n, n))
    blocks = []
    for e in np.unique(ids):
        i, j = np.where(ids == e)
        block = x[i, j]
        gram[np.ix_(i, i)] += block @ block.T
        blocks.append((e, i, block))
    alpha = np.linalg.solve(gram + np.eye(n) * (0.03 * np.trace(gram) / n), target)
    a = ZERO.copy()
    for e, i, block in blocks:
        a[e] = alpha[i] @ block
    return a


def metrics(rows, pairs):
    if len(rows) != len(pairs):
        raise ValueError("incomplete")
    pred = np.array([int(b > a) for a, b in pairs])
    true = np.array([r["y"] for r in rows])
    ok = pred == true
    return {
        "hits": int(ok.sum()),
        "n": len(rows),
        "paired": int(ok.reshape(-1, 2).all(1).sum()),
        "group": [int(block.sum()) for block in np.split(ok, 4)],
        "pred": pred.tolist(),
        "scores": pairs,
    }


def lost(rows, baseline, now):
    return sum(
        a == r["y"] and a != b
        for r, a, b in zip(rows, baseline["pred"], now["pred"], strict=True)
    )


def eligible(hits, previous, loss):
    return hits > previous and loss <= 2


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def checkpoint(path, a, t, tag):
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, rev=REV, round=t, sha=tag, a=a)
    path.with_suffix(".tmp").replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(path, expected, tag, t):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("bad checksum")
    with np.load(path, allow_pickle=False) as f:
        if f["rev"].item() != REV or f["sha"].item() != tag or f["round"].item() != t:
            raise ValueError("wrong revision, experiment or round")
        return f["a"]
