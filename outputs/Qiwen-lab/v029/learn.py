"""A trainable recognition unit. No text, slot IDs, context tags or class labels at infer time."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from measure import read, sha, worker, write
from recall import context_gate, similarities
from twins import build


def features(cos, votes):
    return [float(cos), float(np.mean(votes))]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def fit(rows, mask):
    x = np.array([features(r["trace"]["cos"], r["trace"]["margins"]) for r in rows])
    y = np.array([int(r["gold"] == r["trace"]["slot"]) for r in rows])
    mean = x.mean(0)
    sd = x.std(0)
    z = (x - mean) / sd * mask
    w = np.zeros(2)
    b = 0.0
    for _ in range(1000):
        diff = sigmoid(z @ w + b) - y
        w -= 0.1 * (z.T @ diff / len(z) + 0.01 * w)
        b -= 0.1 * diff.mean()
    return dict(
        w=(w / sd).tolist(),
        b=float(b - mean @ (w / sd)),
        n=len(x),
        positive=int(y.sum()),
    )


def train():
    calibration = [
        x for x in read("first/rows.json") if x["trial"] == 1 and x["split"] == "dev"
    ]
    assert len(calibration) == 40
    return {
        k: fit(calibration, mask)
        for k, mask in dict(joint=[1, 1], cos=[1, 0], support=[0, 1]).items()
    }


def infer(unit, x):
    return float(sigmoid(np.dot(unit["w"], x) + unit["b"]))


def data():
    names, bank, old, ctx, labels = build()
    qs = [
        s + "。"
        for row in Path("blind.txt").read_text().splitlines()
        for s in row.split("|")
    ]
    assert len(set(qs)) == len(qs) == 60 and set(qs).isdisjoint(old + bank)
    return names, bank, qs, ctx, labels


def signals(folder):
    _, _, _, _, labels = data()
    with np.load("extra/features.npz") as t, np.load(folder / "blind.npz") as f:
        cos = similarities(t["bank"], f["pool"])[-1]
        top = np.argsort(
            -f["logits"][:, np.array(labels)[:, 1]], axis=1, kind="stable"
        )[:, :3]
    return cos, top


def run(folder):
    folder.mkdir()
    units = train()
    write(folder / "units.json", units)
    write(
        folder / "lock.json",
        {
            str(k): sha(k)
            for k in [
                "learn.py",
                "learned.md",
                "blind.txt",
                "first/rows.json",
                "extra/features.npz",
                "extra/plastic.npz",
                "twins.txt",
                folder / "units.json",
                "worker.py",
                "twins.py",
                "recall.py",
                "sense.py",
            ]
        },
    )
    _, bank, qs, _, _ = data()
    subprocess.run(
        [sys.executable, "learn.py", "extract", str(folder)],
        input=json.dumps(qs),
        text=True,
        check=True,
    )
    _, top = signals(folder)
    pairs = sorted((bank[j], qs[i]) for i, ids in enumerate(top) for j in ids)
    write(folder / "pairs.json", pairs)
    worker("check", pairs, folder)
    write(
        folder / "measure.json",
        {str(k): sha(k) for k in folder.iterdir() if k.is_file()},
    )


def extract_new(folder):
    import fcntl
    import time

    from plastic import predict

    from sense import extract, peak

    start = time.monotonic()
    with open("../../../work/follow/device.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x, pool, _, info = extract(json.load(sys.stdin))
        with np.load("extra/plastic.npz") as w:
            logits = predict(dict(w), x)[:, 4:]
    np.savez(folder / "blind.npz", pool=pool, logits=logits)
    write(
        folder / "extract.json",
        dict(**info, seconds=time.monotonic() - start, peak_bytes=peak()),
    )


def grade(folder):
    for file, digest in {
        **read(folder / "lock.json"),
        **read(folder / "measure.json"),
    }.items():
        assert sha(file) == digest
    names, bank, qs, obs, labels = data()
    units = read(folder / "units.json")
    cos, top = signals(folder)
    with np.load(folder / "check.npz") as ck:
        scores = dict(
            zip(
                map(tuple, read(folder / "pairs.json")),
                ck["scores"].tolist(),
                strict=True,
            )
        )
    rows = []
    for i, name in enumerate(names):
        for side in [0, 1]:
            anchor = i * 2 + side
            for kind, q in [
                ("true", i * 5 + side),
                ("changed", i * 5 + 2 + side),
                ("shared", i * 5 + 4),
                ("swapped", i * 5 + side),
            ]:
                ctx = obs[anchor ^ 1 if kind == "swapped" else anchor]
                gold = anchor if kind in ("true", "shared") else None
                choices = [
                    int(k) for k in top[q] if context_gate(obs[k], ctx) == "match"
                ]
                j = max(choices, key=lambda k: cos[q, k], default=None)
                pred = {k: None for k in ["fixed", *units]}
                trace = {}
                if j is not None:
                    votes = scores[bank[j], qs[q]]
                    x = features(cos[q, j], votes)
                    probs = {k: infer(unit, x) for k, unit in units.items()}
                    trace = dict(record=bank[j], votes=votes, x=x, scores=probs)
                    if x[0] >= 0.54 and x[1] > 0:
                        pred["fixed"] = j
                    for k, p in probs.items():
                        if p >= 0.5:
                            pred[k] = j
                rows.append(
                    dict(
                        title=name,
                        kind=kind,
                        side=side,
                        ctx=ctx,
                        query=qs[q],
                        top=top[q].tolist(),
                        event=j,
                        gold=gold,
                        trace=trace,
                        pred=pred,
                        records=[
                            dict(text=bank[k], ctx=obs[k], event=k)
                            for k in [i * 2, i * 2 + 1]
                        ],
                    )
                )
    summary = {}
    for key in ["fixed", *units]:
        t = {}
        for kind in ["true", "changed", "swapped", "shared"]:
            subset = [x for x in rows if x["kind"] == kind]
            hit = sum(
                x["pred"][key] is not None and x["pred"][key] == x["gold"]
                for x in subset
            )
            defer = sum(x["pred"][key] is None for x in subset)
            t[kind] = dict(hit=hit, error=len(subset) - defer - hit, defer=defer)
        t["both"] = sum(
            all(
                x["gold"] == x["pred"][key]
                for x in rows
                if x["title"] == title and x["kind"] == "shared"
            )
            for title in names
        )
        t["passed"] = (
            t["true"]["hit"] >= 24 * 0.8
            and max(t[k]["error"] for k in ["changed", "swapped"]) <= 24 * 0.05
        )
        summary[key] = t
    return rows, summary


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    if sys.argv[1] == "extract":
        extract_new(folder)
    elif sys.argv[1] == "run":
        run(folder)
        rows, report = grade(folder)
        write(folder / "rows.json", rows)
        write(folder / "summary.json", report)
        print(report)
