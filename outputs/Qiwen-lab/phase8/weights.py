"""Last-layer additive rank-one expert patches for phase 7/8."""

import hashlib
import io
import json

import mlx.core as mx
import numpy as np
from learn7 import step
from native7 import HERE as PREVIOUS
from native7 import REV, TOKENS, Experiment
from native7 import WORK as PRIOR

from cases import cases
from collect import HERE, WORK

OLD = 128
SLOTS = 146
CHUNK = 16
CHECKPOINT = PREVIOUS / "checks/replay-8.npz"
HASH = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
if (
    HASH
    != json.loads((PREVIOUS / "school.json").read_text())["checkpoints"][
        CHECKPOINT.name
    ]
):
    raise ValueError("initial weights changed")
SIGNATURE = f"{REV}/{HASH}/phase8/16/6536-11836"


def read_block(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def encode(state):
    a, w, bias = state
    ids = np.flatnonzero(np.any(a != 0, axis=(0, 2)))
    out = io.BytesIO()
    np.savez(
        out,
        signature=SIGNATURE,
        ids=ids,
        a=a[:, ids].astype("f"),
        w=w.astype("f"),
        bias=np.float32(bias),
    )
    return out.getvalue()


def expand(z):
    a = np.zeros((2, 256, 512), "f")
    a[:, z["ids"]] = z["a"]
    if z["w"].shape != (2048,) or any(
        not np.isfinite(z[k]).all() for k in ("a", "w", "bias")
    ):
        raise ValueError("bad patch")
    return a, z["w"], float(z["bias"])


def decode(blob):
    z = read_block(io.BytesIO(blob))
    if z["signature"].item() != SIGNATURE:
        raise ValueError("base mismatch")
    return expand(z)


def base():
    z = read_block(CHECKPOINT)
    return expand(z), z["b"]


def features(raw, d, labels):
    n = len(labels)
    if len(raw["ids"]) != 2 * n:
        raise ValueError("two orders required per example")
    rms = np.sqrt((raw["u"].astype("d") ** 2).mean(1) + 1e-6)
    y = np.repeat([1 if tool == "add_task" else -1 for domain, tool in labels], 2)
    c = np.repeat([1 if domain == "A" else -1 for domain, tool in labels], 2)
    return {
        "x": raw["x"] * raw["p"][:, :, None],
        "ids": raw["ids"],
        "g": raw["g"].astype("d"),
        "target": (12 * y * rms - raw["u"] @ d) / np.linalg.norm(d),
        "c": c,
    }


def train(state, sets):
    """Each update is a residual least-squares step on confirmed examples only."""
    a, w, bias = state
    a = a.copy()
    f = {k: np.concatenate([z[k] for z in sets]) for k in sets[0]}
    c = f["c"]
    g = f["g"]
    # Anchor the threshold to the previous model on a single-domain correction.
    if np.unique(c).size == 2:
        center = g.mean(0)
        w = step(g - center, c, w, 1e-4)
        bias = -center @ w
    else:
        w = step(g, c - bias, w, 1e-4)
    for dom in (0, 1):
        selected = c == 1 - 2 * dom
        if not selected.any():
            continue
        ids = f["ids"][selected]
        active, inv = np.unique(ids, return_inverse=True)
        x = np.zeros((len(ids), len(active), 512), "d")
        x[np.arange(len(ids))[:, None], inv.reshape(ids.shape)] = f["x"][selected]
        a[dom, active] = step(
            x.reshape(len(ids), -1),
            f["target"][selected],
            a[dom, active].reshape(-1).astype("d"),
            1e-6,
        ).reshape(-1, 512)
    return a, w.astype("f"), float(np.float32(bias))


def bank(state):
    a, w, bias = state
    return tuple(mx.array(v, dtype=mx.float32) for v in (a, DIRECTION, w, bias))


INITIAL, DIRECTION = base()


class Runtime:
    def __init__(self):
        self.m = Experiment(SLOTS)
        self.rows = cases()
        meta = json.loads((HERE / "cases.json").read_text())
        if (meta["revision"], meta["chunk"], meta["rows"]) != (REV, CHUNK, self.rows):
            raise ValueError("cache metadata mismatch")
        raw = read_block(WORK / "raw.npz")
        h = raw.pop("h")
        self.h = mx.array(h).view(mx.bfloat16)
        if self.h.shape != (608, 1, 1, 2048):
            raise ValueError(self.h.shape)
        self.raw = raw
        old = read_block(PRIOR / "school.npz")
        if not np.array_equal(self.m.d, old["d"]) or not np.array_equal(
            raw["d"], old["d"]
        ):
            raise ValueError("different model")
        self.d = self.m.d.astype("d")
        prior = json.loads((PREVIOUS / "dataset.json").read_text())[:OLD]
        self.anchor = features(old, self.d, [(r["domain"], r["want"]) for r in prior])
        self.layer = self.m.model.layers[-1]
        self.lm = self.m.model.language_model
        for tap in (self.m.patch, self.m.gate):
            tap.enabled = True
        self.groups = {
            k: [i for i, r in enumerate(self.rows) if r["split"] == k]
            for k in {r["split"] for r in self.rows}
        }

    def example(self, i):
        r = self.rows[i]
        if r["split"] != "feedback":
            raise ValueError("held out")
        raw = {k: self.raw[k][2 * i : 2 * i + 2] for k in ("x", "p", "ids", "g", "u")}
        return features(raw, self.d, [(r["domain"], r["want"])])

    def one(self, i, adapter):
        self.m.patch.active = adapter is not None
        self.m.patch.bank = adapter
        pair = []
        for j in (2 * i, 2 * i + 1):
            h = self.h[j]
            out = h + self.layer.mlp(self.layer.post_attention_layernorm(h))
            pred = mx.argmax(self.lm.lm_head(self.lm.model.norm(out))[0, 0]).item()
            pair.append(pred)
        return pair

    def evaluate(self, indices, state):
        adapter = bank(state) if state is not None else None
        return [self.one(i, adapter) for i in indices]

    def correct(self, i, pair):
        return pair == [TOKENS[int(self.rows[i]["want"] == "add_task")]] * 2

    def close(self):
        self.m.close()
