"""Inference export. No trial text, no per-phrase assignments, no optimizer."""

from pathlib import Path
import numpy as np
from io292 import read, write, sha
from run293 import inputs, OLD
from network import unit


def rawparts(z):
    for i in range(4):
        for j in (0, 2):
            yield z["hidden"][:, i, j : j + 2].astype(float).mean(1)
    yield z["end"].astype(float)
    yield z["pool"][:, -1].astype(float)


def logits(z):
    a = z["logits"].astype(float).reshape(-1, 2, 2, 3)
    return (a - a.mean(-1, keepdims=True)).mean(2).reshape(-1, 6)


def export(out, formal, follow, cache):
    data = inputs(cache)
    keys = sorted(
        r["text"]
        for r in read(formal / "training.json") + read(follow / "feedback.json")
    )
    idx = [list(data["texts"]).index(t) for t in keys]
    center = np.stack([unit(raw[idx]).mean(0) for raw in rawparts(data)])
    l = logits(data)[idx]
    mean = l.mean(0)
    spread = np.sqrt(np.mean((l - mean) ** 2, 0) + 1e-6)
    with np.load(follow / "active.npz") as p:
        np.savez(
            out,
            **dict(p),
            center=center,
            mean=mean,
            spread=spread,
            rule=np.load(OLD / "additional/active.npy"),
        )
    write(
        out.with_suffix(".json"),
        dict(sha=sha(out), model=read(cache / "0.json")["model"]),
    )


def transform(data, m):
    x = [
        unit(unit(part) - center)
        for center, part in zip(m["center"], rawparts(data), strict=True)
    ]
    return np.hstack(
        [
            np.sqrt(0.55) * unit(np.hstack(x[:8])),
            np.sqrt(0.30) * unit((logits(data) - m["mean"]) / m["spread"]),
            np.sqrt(0.15) * unit(np.hstack(x[8:])),
        ]
    )


if __name__ == "__main__":
    export(Path("semantic.npz"), Path("formal"), Path("followup"), Path("cache"))
