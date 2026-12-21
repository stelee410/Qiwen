"""A fresh process receives only public queries, and the capabilities assigned to its arm."""

import hashlib
import json
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np

from backbone import extract, peak
from facts import KEYS, answer
from plastic import fit, predict


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(job):
    start = monotonic()
    mode = job["mode"]
    train = mode == "train"
    has_net = mode in ("C", "D")
    has_fact = mode in ("B", "D")
    assert set(job) == (
        {"mode", "queries", "labels"}
        if train
        else {"mode", "queries"} | ({"facts"} if has_fact else set())
    )
    inputs = sorted(Path(".").iterdir())
    assert [f.name for f in inputs] == (
        [f"{j}.npz" for j in range(6)] if has_net else []
    )
    x, b, info = extract(job["queries"])
    print(
        mode,
        os.getpid(),
        "features",
        x.shape,
        round(monotonic() - start, 1),
        "s",
        file=sys.stderr,
        flush=True,
    )
    result = dict(
        info=info,
        pid=os.getpid(),
        mode=mode,
        received=list(job),
        files={f.name: sha(f) for f in inputs},
        base=b.tolist(),
        runs=[],
    )
    for j in range(6):
        p = Path(f"{j}.npz")
        if train:
            weights, trace = fit(x, b, job["labels"][j])
            np.savez(p, **weights)
            delta = predict(weights, x)
            result["runs"].append(
                dict(
                    trace=trace,
                    digest=sha(p),
                    action=(b + delta[:, :4]).argmax(1).tolist(),
                    index=delta[:, 4:].argmax(1).tolist(),
                )
            )
            print(
                "trained",
                j,
                trace[-1],
                round(monotonic() - start, 1),
                file=sys.stderr,
                flush=True,
            )
        else:
            delta = np.zeros((len(x), 28), np.float32)
            if has_net:
                with np.load(p, allow_pickle=False) as arr:
                    delta = predict(dict(arr), x)
            facts = job["facts"][j] if has_fact else None
            pred = [
                answer(q, y, z, facts)
                for q, y, z in zip(job["queries"], b, delta, strict=True)
            ]
            direct = [facts[k]["value"] if has_fact else None for k in KEYS]
            result["runs"].append(dict(pred=pred, direct=direct))
    result.update(seconds=monotonic() - start, peak_bytes=peak())
    return result


if __name__ == "__main__":
    json.dump(
        run(json.load(sys.stdin)), sys.stdout, ensure_ascii=False, allow_nan=False
    )
