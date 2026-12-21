"""Incremental residual ridge updates. No holdout rows enter the fit."""

import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np

from lesson import dataset

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / "work/phase7"
ROUND = 8


def load(lessons_only=False):
    data = dataset()
    assert data == json.loads((HERE / "dataset.json").read_text())
    if lessons_only:
        data = data[:128]
    with np.load(WORK / ("school.npz" if lessons_only else "features.npz")) as f:
        train_ids = np.unique(f["ids"][:256])
        x = np.zeros((len(data) * 2, len(train_ids) + 1, 512), dtype="f")
        lookup = np.full(256, len(train_ids))
        lookup[train_ids] = np.arange(len(train_ids))
        x[np.arange(len(x))[:, None], lookup[f["ids"]]] = f["x"] * f["p"][:, :, None]
        x = x[:, :-1].reshape(len(x), -1).astype("d")
        g = f["g"].astype("d")
        d = f["d"].astype("d")
        u = f["u"].astype("d")
        base = u @ d
        rms = np.sqrt((u**2).mean(1) + 1e-6)
        raw = np.where(f["top"] == 11836, 1.0, -1.0)
    # A fixed output direction maximises the difference of the two suffix logits.
    y = np.repeat([1 if r["want"] == "add_task" else -1 for r in data], 2)
    context = np.repeat([1 if r["domain"] == "A" else -1 for r in data], 2)
    return {
        "data": data,
        "idx": train_ids,
        "x": x,
        "g": g,
        "b": d / np.linalg.norm(d),
        "raw": raw,
        "scale": np.linalg.norm(d) / rms,
        "base": base / rms,
        "y": y,
        "context": context,
    }


def curriculum(seed):
    order = np.random.default_rng(seed).permutation(32)
    return [
        np.array(
            [
                2 * (dom * 64 + 2 * i + timed) + o
                for i in block
                for dom in range(2)
                for timed in range(2)
                for o in range(2)
            ]
        )
        for block in order.reshape(ROUND, -1)
    ]


def step(z, y, w, reg):
    """Correct prediction residuals using a regularized dual solve."""
    gram = z @ z.T
    lam = reg * np.linalg.eigvalsh(gram)[-1]
    return w + z.T @ np.linalg.solve(gram + np.eye(len(z)) * lam, y - z @ w)


def blank(f):
    return np.zeros((2, f["x"].shape[1])), np.zeros(f["g"].shape[1]), 0.0


def update(f, state, rows, joint=False, reverse=False):
    assert len(rows) > 0 and min(rows) >= 0 and max(rows) < 256
    a, w, bias = state
    a = a.copy()
    if not joint:
        g = f["g"][rows]
        c = f["context"][rows]
        mean = g.mean(0)
        if len(set(c)) == 1:
            w = np.zeros_like(w)
            bias = float(c[0])
        else:
            w = step(g - mean, c, w, 1e-4)
            bias = float(-mean @ w)
    for dom in (0, 1):
        r = rows if joint else rows[f["context"][rows] == 1 - 2 * dom]
        if len(r) == 0:
            continue
        target = (12 * f["y"][r] * (-1 if reverse else 1) - f["base"][r]) / f["scale"][
            r
        ]
        a[dom] = step(f["x"][r], target, a[dom], 1e-6)
        if joint:
            a[1] = a[0]
            break
    return a, w, bias


def scores(f, state):
    if state is None:
        return f["raw"], None
    a, w, bias = state
    route = (f["g"] @ w + bias < 0).astype(int)
    y = f["base"] + f["scale"] * (f["x"] @ a.T)[np.arange(len(route)), route]
    return y, route


def metrics(f, state):
    y, r = scores(f, state)
    correct = (y * f["y"] > 0).reshape(-1, 2).all(1)
    rec = {
        k: int(correct[s].sum())
        for k, s in {
            "train": slice(128),
            "main": slice(128, 176),
            "known": slice(128, 160),
            "novel": slice(160, 176),
            "transfer": slice(176, None),
            "total": slice(128, None),
        }.items()
    }
    for k in "AB":
        rec[k] = sum(
            int(correct[i])
            for i, d in enumerate(f["data"])
            if i >= 128 and d["domain"] == k
        )
    rec["context"] = (
        int(((1 - 2 * r) == f["context"]).reshape(-1, 2).all(1)[128:].sum())
        if r is not None
        else None
    )
    rec["disagree"] = int(((y[256::2] > 0) != (y[257::2] > 0)).sum())
    return rec


def export(f, state, path):
    a, w, bias = state
    used = np.any(a.reshape(2, -1, 512) != 0, axis=(0, 2))
    np.savez(
        path,
        ids=f["idx"][used],
        a=a.reshape(2, -1, 512)[:, used].astype("f"),
        b=f["b"].astype("f"),
        w=w.astype("f"),
        bias=np.float32(bias),
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiment(seed, f):
    plan = curriculum(seed)
    runs = {}
    for mode in ("replay", "latest", "repeat", "joint", "refit", "wrong"):
        state = blank(f)
        rows = []
        hist = [metrics(f, None)]
        for i, batch in enumerate(plan, 1):
            if mode == "repeat":
                batch = plan[0]
            rows.append(batch)
            ix = batch if mode in ("latest", "repeat") else np.concatenate(rows)
            if mode == "refit":
                state = blank(f)
            state = update(f, state, ix, joint=mode == "joint", reverse=mode == "wrong")
            rec = metrics(f, state)
            if mode == "replay" and seed == 130:
                rec["sha256"] = export(f, state, HERE / f"r{i}.npz")
            hist.append(rec)
        runs[mode] = hist
    return {"seed": seed, "plan": [(b[::2] // 2).tolist() for b in plan], "runs": runs}


def main():
    start = time.perf_counter()
    f = load()
    results = [experiment(seed, f) for seed in range(130, 135)]
    (HERE / "history.json").write_text(json.dumps(results, indent=2))
    for k, v in results[0]["runs"].items():
        print(k, [r["total"] for r in v], v[-1])
    meta = {
        "train_s": time.perf_counter() - start,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "training_experts": f["idx"].tolist(),
    }
    (HERE / "fit.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
