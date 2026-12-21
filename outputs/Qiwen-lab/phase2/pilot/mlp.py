"""Train both LoRA factors from labelled Qwen MLP activations. Test data is never used here."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import hashlib
import os
import resource
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from cases import build, pair
from common import adapter, cmd, digest, encode, footprint, model, save, server, verify
from extract import features, read_model


def run():
    start = time.monotonic()
    verify(model)
    data = [
        (g, t, y)
        for part in ["train", "dev"]
        for g, q, k in build(part)
        for t, y in pair((g, q, k))
    ]
    n = 2 * len(build("train"))
    with server(cmd, {}, "/health") as (p, _, _):
        tokens = [encode(p, t) for _, t, _ in data]
        assert encode(p, "A") == [32] and encode(p, "B") == [33]
    net = read_model()
    values = []
    states = []
    for i in range(0, len(tokens), 12):
        x, u = features(net, tokens[i : i + 12])
        values.append(np.array(x))
        states.append(np.array(u))
    X = np.vstack(values)
    U = np.vstack(states)
    E = np.array(net[0][32:34].astype(mx.float32))
    norm = np.array(net[1].astype(mx.float32))
    del net
    mx.clear_cache()
    print(
        "samples",
        len(X),
        "seconds",
        time.monotonic() - start,
        "memory MiB",
        footprint(os.getpid()),
        flush=True,
    )
    # Right preconditioning by training-only regularized SVD. Both factors remain trainable.
    x = X[:n].astype("d")
    w, v = np.linalg.eigh(x @ x.T)
    w = np.maximum(w, 0)
    proj = (x.T @ v / np.sqrt(w + 1e-6) / np.sqrt(w + 0.003 * w.max())).astype("f")
    z = mx.array(X @ proj)
    base = mx.array(U)
    norm = mx.array(norm)
    emb = mx.array(E)
    raw = mx.fast.rms_norm(base, norm, 1e-6) @ emb.T

    def fit(flip):
        target = mx.array(
            [int((y == "B") ^ (flip and g == "dated")) for g, _, y in data]
        )
        mx.random.seed(123)
        rank = 4
        A = mx.random.normal((n, rank)) * 0.01
        B = mx.random.normal((rank, 2560)) * 0.001

        def logits(a, b):
            delta = z @ a @ b
            return mx.fast.rms_norm(base + delta, norm, 1e-6) @ emb.T

        def loss(a, b):
            L = logits(a, b)[:n]
            correct = mx.take_along_axis(L, target[:n, None], axis=1).squeeze(1)
            return (mx.logsumexp(L, axis=1) - correct).mean() + 0.01 * (
                mx.square(a).mean() + mx.square(b).mean()
            )

        def metrics(L):
            hit = mx.argmax(L, axis=1) == target
            return [
                round(float(h.reshape(-1, 2).all(axis=1).mean()), 4)
                for h in [hit[:n], hit[n:]]
            ]

        vg = mx.value_and_grad(loss, argnums=(0, 1))
        moms = [(0, 0), (0, 0)]
        best = (-1, -1)
        curve = []
        for step in range(1, 121):
            lossval, grads = vg(A, B)
            nxt = []
            for k, (p, g) in enumerate(zip([A, B], grads)):
                m, r = moms[k]
                m = 0.9 * m + 0.1 * g
                r = 0.999 * r + 0.001 * g * g
                moms[k] = (m, r)
                nxt.append(
                    p
                    - 0.012
                    * (m / (1 - 0.9**step))
                    / (mx.sqrt(r / (1 - 0.999**step)) + 1e-8)
                )
            A, B = nxt
            mx.eval(A, B, moms)
            if step % 5 == 0:
                tr, valid = metrics(logits(A, B))
                curve.append([step, float(lossval), tr, valid])
                if (valid, tr) > best:
                    best = (valid, tr)
                    chosen = (step, proj @ np.array(A), np.array(B))
        step, a, b = chosen
        fn = Path("reversed.gguf" if flip else "personal.gguf")
        adapter(fn, a.T, b.T)
        print(fn, metrics(raw), step, best, flush=True)
        return dict(
            file=fn.name,
            sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),
            size=fn.stat().st_size,
            step=step,
            rank=rank,
            curve=curve,
            base=metrics(raw),
        )

    report = dict(
        base_sha=digest,
        train=n,
        dev=len(data) - n,
        original=fit(False),
        reversed=fit(True),
    )
    report.update(
        seconds=time.monotonic() - start,
        mlx_peak_mib=mx.get_peak_memory() / 2**20,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    save("train.json", report)


if __name__ == "__main__":
    run()
