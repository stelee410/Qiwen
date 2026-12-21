"""Interruptible 4B or 9B feature extraction. Training reads no evaluation rows."""

import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

from samples import plans, training

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase3"))
from stream_fit import (
    adapter,
    blocks,
    configuration,
    mx,
    prepare,
    rows,
    save,
    server,
    step,
    verify,
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fit(X, U, direction, data, ids, flip=False):
    # Fixed phase3 hyperparameters, with contrast only for complete pairs.
    x = X[ids, :, 0]
    u = U[ids]
    rms = np.sqrt(np.mean(u * u, axis=-1) + 1e-6)
    norm = np.linalg.norm(direction)
    y = np.array([1.0 if data[i][2] else -1.0 for i in ids])[:, None] * (
        -1 if flip else 1
    )
    d = (12 * y * rms - u @ direction) / norm
    zs = [x, X[ids, :, 1]]
    ds = [d, np.zeros_like(d)]
    if len(ids) > 1:
        assert all(a % 2 == 0 and b == a + 1 for a, b in zip(ids[::2], ids[1::2]))
        zs.append(2 * (x[::2] - x[1::2]))
        ds.append(2 * (d[::2] - d[1::2]))
    z = np.concatenate(zs).reshape(-1, x.shape[-1])
    target = np.concatenate(ds).ravel()
    w, v = np.linalg.eigh(z @ z.T)
    a = z.T @ (v @ ((v.T @ target) / (np.maximum(w, 0) + w.max() * 1e-6)))
    b = direction / norm
    if not np.isfinite(a).all():
        raise ValueError("nonfinite fit")
    return a[None, :], b[:, None]


def resume_state(file, signature):
    if digest(file) != Path("checkpoint.sha").read_text():
        raise ValueError("checkpoint bytes changed")
    with np.load(file, allow_pickle=False) as z:
        if z["signature"].item() != signature:
            raise ValueError("incompatible checkpoint")
        layer = int(z["layer"].item())
        if not 0 < layer < 32:
            raise ValueError("bad layer")
        return layer, [
            tuple(mx.array(z[f"x{i}_{j}"]) for j in range(3)) for i in range(2)
        ]


def run():
    start = time.monotonic()
    os.umask(0o077)
    path, flags, base = configuration("--four" not in sys.argv)
    verify(path)
    data = training()
    if "--labels" in sys.argv:
        labels = json.loads(Path("labels.json").read_text())
        if len(labels) != len(data) or not all(
            type(i) is int and i in (0, 1) for i in labels
        ):
            raise ValueError("expected 64 binary corrections")
        data = [(g, q, y) for (g, q, _), y in zip(data, labels)]
    signature = hashlib.sha256(
        json.dumps([base, data, "orders-01-v1"]).encode()
    ).hexdigest()
    checkpoint = Path("checkpoint.npz")
    if checkpoint.exists():
        offset, states = resume_state(checkpoint, signature)
    else:
        offset = 0
        with server(flags + ["--reasoning-budget", "0"], {}, "/health") as (p, _, _):
            tok = [rows(p, data, r) for r in [False, True]]
    mx.set_cache_limit(96 * 2**20)
    iterator = blocks(path, start_layer=offset)
    embed, norm = next(iterator)
    direction = (
        np.array(norm).astype(float)
        * np.diff(np.array(embed([6536, 11836], output=True)).astype(float), axis=0)[0]
    )
    if not offset:
        states = [prepare(embed, t) for t in tok]
    for layer, l in enumerate(iterator, start=offset):
        states = [step(l, *s, final=layer == 31) for s in states]
        del l
        print("layer", layer + 1, round(time.monotonic() - start, 3), flush=True)
        if layer < 31 and Path("pause").exists():
            arrays = {
                f"x{i}_{j}": np.array(t)
                for i, state in enumerate(states)
                for j, t in enumerate(state)
            }
            np.savez("part.npz", layer=layer + 1, signature=signature, **arrays)
            Path("checkpoint.sha").write_text(digest(Path("part.npz")))
            Path("part.npz").replace(checkpoint)
            print("paused", layer + 1, checkpoint.stat().st_size, flush=True)
            return 75
    X, U = [np.stack(t, axis=1) for t in zip(*states)]
    records = {}
    for name, ids in plans().items():
        a, b = fit(X, U, direction, data, ids, name == "reverse")
        file = Path(name + ".gguf")
        adapter(file, a, b)
        records[name] = dict(
            ids=ids,
            sha=digest(file),
            size=file.stat().st_size,
            reverse=name == "reverse",
        )
    save(
        "versions.json",
        dict(
            base=base,
            signature=signature,
            records=records,
            offset=offset,
            seconds=time.monotonic() - start,
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        ),
    )
    print("done", len(records), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(run())
