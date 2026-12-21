"""A small learner over two named semantic axes and original MoE expert IDs."""

import hashlib
import io
import json

import numpy as np
from learn7 import step
from weights import SIGNATURE, bank, decode, features

from semantic import AXES
from syllabus import HERE

START_FILE = HERE.parent / "phase8/snapshots/paired-170.npz"
START = decode(START_FILE.read_bytes())
SIGN = hashlib.sha256(
    START_FILE.read_bytes() + SIGNATURE.encode() + json.dumps(AXES).encode()
).hexdigest()
TOOLS = ["add_event", "add_task"]
# Axis bits: 0 work, 1 family; 0 explicit time, 1 date only. No tool assignment.
STRUCTURES = [(0, 0, 0, 0), (0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 2, 3)]
NAMES = ["constant", "scene", "time", "interaction"]


def concepts(pair):
    a = np.asarray(pair)
    if a.shape[-2:] != (2, 2) or not np.isfinite(a).all():
        raise ValueError("invalid concepts")
    bits = np.argmax(a, axis=-1)
    return 2 * bits[..., 0] + bits[..., 1]


def induce(keys, y):
    # Penalize each additional leaf by the equivalent of one training error.
    keys = np.asarray(keys, dtype=int)
    y = np.asarray(y, dtype=int)
    if (
        not len(keys)
        or len(keys) != len(y)
        or not np.isin(y, [0, 1]).all()
        or not np.isin(keys, range(4)).all()
    ):
        raise ValueError("invalid feedback")
    scores = []
    for mapping in STRUCTURES:
        leaves = np.asarray(mapping)[keys]
        counts = np.zeros((max(mapping) + 1, 2), dtype=int)
        np.add.at(counts, (leaves, y), 1)
        mistakes = int(counts.min(axis=1).sum())
        scores.append(
            {
                "counts": counts.tolist(),
                "cost": mistakes + len(counts) - 1,
                "errors": mistakes,
            }
        )
    best = min(range(len(scores)), key=lambda i: scores[i]["cost"])
    return {
        "kind": NAMES[best],
        "mapping": list(STRUCTURES[best]),
        "counts": scores[best]["counts"],
        "candidates": scores,
    }


def fit(examples):
    # Inputs: semantic cell (predicted or confirmed scene), confirmed tool, two orders of frozen activations.
    # No gold time, no test cases and no prior tool mapping.
    keys = [key for key, y, obs in examples]
    rule = induce(keys, [y for key, y, obs in examples])
    parts = {}
    for leaf, counts in enumerate(rule["counts"]):
        if sum(counts) < 2 or max(counts) < 0.75 * sum(counts):
            continue
        obs = [f for key, y, f in examples if rule["mapping"][key] == leaf]
        f = {k: np.concatenate([r[k] for r in obs]) for k in ("x", "ids", "target")}
        ids, inv = np.unique(f["ids"], return_inverse=True)
        z = np.zeros((len(f["ids"]), len(ids), 512), "d")
        z[np.arange(len(z))[:, None], inv.reshape(f["ids"].shape)] = f["x"]
        z = z.reshape(len(z), -1)
        a = step(z, f["target"], np.zeros(z.shape[1]), 1e-6)
        parts[leaf] = (ids, a.reshape(-1, 512).astype("f"))
    return rule, parts


def observation(key, tool, raw, d):
    if tool not in TOOLS:
        raise ValueError("unknown tool")
    # Keep only skill features. The old feature helper's scene field is unused.
    f = features(raw, d, [("A", tool)])
    return int(key), TOOLS.index(tool), {k: f[k] for k in ("x", "ids", "target")}


def adapters(model):
    rule, parts = model
    fallback = bank(START)
    table = {}
    for leaf, (ids, a) in parts.items():
        full = np.zeros((2, 256, 512), "f")
        full[:, ids] = a
        table[leaf] = bank((full, np.zeros(2048, "f"), 1.0))
    return [table.get(leaf, fallback) for leaf in rule["mapping"]]


def describe(model, key):
    rule, parts = model
    leaf = rule["mapping"][key]
    n = rule["counts"][leaf]
    return {
        "leaf": leaf,
        "support": n,
        "learned": leaf in parts,
        "majority": TOOLS[int(np.argmax(n))] if leaf in parts else None,
    }


def dump(model):
    rule, parts = model
    out = io.BytesIO()
    arrays = {}
    for k, (ids, a) in parts.items():
        arrays["ids" + str(k)] = ids
        arrays["a" + str(k)] = a
    np.savez(out, signature=SIGN, rule=json.dumps(rule), **arrays)
    return out.getvalue()


def restore(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        if z["signature"].item() != SIGN:
            raise ValueError("incompatible snapshot")
        rule = json.loads(z["rule"].item())
        parts = {}
        for k in set(rule["mapping"]):
            if "ids" + str(k) not in z:
                continue
            ids = z["ids" + str(k)]
            a = z["a" + str(k)]
            if (
                a.shape != (len(ids), 512)
                or not np.isfinite(a).all()
                or not np.isin(ids, range(256)).all()
            ):
                raise ValueError("invalid expert patch")
            parts[k] = (ids, a)
        return rule, parts
