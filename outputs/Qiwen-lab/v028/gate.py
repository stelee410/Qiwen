"""Three-way least-squares control and isolated probes. No import of dataset or scores."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from backbone import extract, peak
from facts import answer
from plastic import features, predict


def learn(x, labels):
    m = x.mean(0)
    xc = x - m
    y = np.eye(3)[labels]
    gram = xc @ xc.T
    alpha = np.linalg.solve(
        gram + np.eye(len(x)) * (0.03 * np.trace(gram) / len(x)), y - y.mean(0)
    )
    w = xc.T @ alpha
    return dict(w=w.astype("f"), b=(y.mean(0) - m @ w).astype("f"))


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))


def run(j):
    p = Path(".")
    files = sorted(f.name for f in p.iterdir())
    mode = j["mode"]
    if mode == "fit":
        assert not files
    if mode == "probe":
        assert files == [f"{i}.npz" for i in range(6)] + ["gate.npz"]
        assert set(j) == {"mode", "queries"}
    x, b, info = extract(j["queries"])
    z = np.array(features(x))
    if mode == "fit":
        w = learn(z, j["labels"])
        np.savez("gate.npz", **w)
        np.save("events.npy", unit(z[np.array(j["labels"]) == 0]))
        return {"pid": os.getpid(), "count": len(x)}
    if mode == "retrieval":
        assert files == ["events.npy"]
        return {
            "pid": os.getpid(),
            "nearest": (unit(z) @ np.load("events.npy").T).argmax(1).tolist(),
        }
    with np.load("gate.npz") as f:
        mask = (z @ f["w"] + f["b"]).argmax(1)
    out = dict(
        files=files,
        pid=os.getpid(),
        base=b.argmax(1).tolist(),
        gate=mask.tolist(),
        arms=[],
    )
    for i in range(6):
        with np.load(f"{i}.npz") as f:
            d = predict(dict(f), x)
        both = {}
        for k in ("plain", "gated"):
            if k == "gated":
                d[mask != 0, 4:] = 0
                d[mask == 2, :4] = 0
            both[k] = [
                answer(q, a, c, None)
                for q, a, c in zip(j["queries"], b, d, strict=True)
            ]
        out["arms"].append(both)
    out["peak_bytes"] = peak()
    return out


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin)), sys.stdout, allow_nan=False)
