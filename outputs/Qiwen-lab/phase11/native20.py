"""Fit and persist edits to original 4-bit expert codes. No changes to the SSD pack."""

import hashlib
import json

import mlx.core as mx
import numpy as np
from bench import swap, usage
from pager import Slots
from prepare import LAYERS, PACK, REV, SIZES, STRIDE, N

from data20 import ROOT, WORK, datasets, save, signature
from engine20 import Engine


def hashbytes(blob):
    return hashlib.sha256(blob).hexdigest()


def matrix(e):
    if not 0 <= e < N:
        raise ValueError("bad expert ID")
    with PACK.open("rb") as f:
        f.seek(((LAYERS - 1) * N + int(e)) * STRIDE)
        w = np.frombuffer(f.read(SIZES[0]), "<u4").reshape(2048, 64)
        scales = np.frombuffer(f.read(SIZES[1]), "<u2").reshape(2048, 8)
    return w, np.asarray(
        mx.array(scales.copy()).view(mx.bfloat16).astype(mx.float32)
    ).copy()


def features(a, ids):
    x = a["x"].astype("d") * a["p"][:, :, None]
    z = np.stack([(x * (a["ids"] == i)[:, :, None]).sum(1) for i in ids], axis=1)
    return z.reshape(len(x), -1)


def fit(a, y):
    n = len(y)
    if n != 16:
        raise ValueError("use the fixed source budget")
    tr = {k: a[k][:n] for k in ("x", "ids", "p", "u")}
    mass = np.bincount(tr["ids"].ravel(), weights=tr["p"].ravel(), minlength=256)
    ids = np.argsort(-mass)[:12]
    z = features(tr, ids)
    d = a["direction"].astype("d")
    u = tr["u"].astype("d")
    rms = np.sqrt((u * u).mean(1) + 1e-6)
    target = ((2 * y - 1) * 5 * rms - u @ d) / np.linalg.norm(d)
    gram = z @ z.T
    coeff = z.T @ np.linalg.solve(
        gram + np.eye(n) * np.linalg.eigvalsh(gram)[-1] * 0.001, target
    )
    return ids, coeff.reshape(len(ids), 512), d / np.linalg.norm(d)


def quantize(w, s, b, goal):
    # Greedily approximate b^T delta-W, using one integer code step per edited entry.
    # Prefer rows with high effect per unit of parameter change.
    x = np.arange(512)
    shifts = (x % 8).astype("u4") * 4
    q = ((w[:, x // 8] >> shifts) & 15).astype("i1")
    step = s[:, x // 64].astype("d")
    signed = b[:, None] * step
    change = np.sign(signed) * np.sign(goal[None, :])
    available = (q + change >= 0) & (q + change <= 15) & (change != 0)
    order = np.argsort(-(np.abs(b[:, None]) / (1e-12 + np.abs(s))), axis=0)[:, x // 64]
    units = np.where(available, np.abs(signed), 0.0)[order, x]
    used = (np.cumsum(units, axis=0) - 0.5 * units <= np.abs(goal)) & (units > 0)
    d = np.zeros_like(q)
    d[order, x] = (used * change[order, x]).astype("i1")
    new = q + d
    if new.min() < 0 or new.max() > 15:
        raise ValueError("overflow")
    packed = np.bitwise_or.reduce(
        (new.astype("u4") << shifts).reshape(2048, 64, 8), axis=2
    )
    return packed, int(np.count_nonzero(d))


class Overlay:
    def __init__(self, m):
        self.m = m
        self.orig = m.store.read
        self.current = {}

        def read(offset, buffers):
            self.orig(offset, buffers)
            e = offset // STRIDE - (LAYERS - 1) * N
            if e in self.current:
                np.copyto(buffers[0], self.current[e])

        m.store.read = read

    def set(self, weights):
        mx.synchronize()
        self.current = weights
        pager = self.m.layer.mlp.switch_mlp
        pager.slots = Slots(self.m.store.count)


def store(path, weights, name):
    arrays = {}
    for e, w in weights.items():
        old, _ = matrix(e)
        index = np.flatnonzero((old != w).ravel()).astype("u4")
        arrays[f"i{e}"] = index
        arrays[f"w{e}"] = w.ravel()[index]
        arrays[f"h{e}"] = hashbytes(old.tobytes())
    np.savez_compressed(path, ids=list(weights), name=name, rev=REV, **arrays)
    return hashbytes(path.read_bytes())


def restore(path, expected):
    if hashbytes(path.read_bytes()) != expected:
        raise ValueError("checkpoint hash mismatch")
    weights = {}
    with np.load(path, allow_pickle=False) as z:
        if z["rev"].item() != REV:
            raise ValueError("revision")
        for item in z["ids"]:
            e = int(item)
            old, _ = matrix(e)
            if hashbytes(old.tobytes()) != z[f"h{e}"].item():
                raise ValueError("expert changed")
            w = old.copy()
            w.ravel()[z[f"i{e}"]] = z[f"w{e}"]
            weights[e] = w
    return weights


def score(y, pred):
    y = np.array(y, dtype=int)
    pred = np.array(pred, dtype=int)
    return {
        "n": len(y),
        "hits": int((y == pred).sum()),
        "pairs": int((y == pred).reshape(-1, 2).all(1).sum()),
        "false_permits": int(((y == 0) & (pred == 1)).sum()),
        "pred": pred.tolist(),
    }


def binary(pairs):
    return (pairs[:, 1] > pairs[:, 0]).astype(int)


def gate(old, new):
    return (
        new["hits"] > old["hits"]
        and new["false_permits"] <= old["false_permits"]
        and new["hits"] >= 7
    )


def run():
    data = datasets()
    old = json.loads((ROOT / "before.json").read_text())
    if signature(data) != old["sha"]:
        raise ValueError("old data")
    m = Engine()
    ov = Overlay(m)
    report = {}
    try:
        for s in ["A", "B"]:
            sub = [r for r in data if r["stream"] == s]
            prior = [
                o
                for r, o in zip(data, old["decisions"], strict=True)
                if r["stream"] == s
            ]
            base = np.array([o["permit"] for o in prior])
            guard = np.array([o["ask"] for o in prior])
            y = np.array([r["y"] for r in sub])
            assert all(r["split"] == "train" for r in sub[:16]) and all(
                r["split"] == "val" for r in sub[16:24]
            )
            for method in ["neutral", "concept"]:
                name = s + method
                with np.load(WORK / (name + ".npz")) as f:
                    a = {k: f[k] for k in f.files}
                if a["sha"].item() != signature(data):
                    raise ValueError("stale cache")
                ids, coeff, b = fit(a, y[:16])
                frozen = binary(a["pair"])
                val = slice(16, 24)

                def replay(indices, a=a):
                    return np.stack([m.replay(a["tail"][i]) for i in indices])

                ov.set({})
                np.testing.assert_array_equal(replay(range(24)), a["pair"][:24])
                choices = []
                best = None
                for scale in [0.5, 1.0, 2.0]:
                    patch = {}
                    changes = 0
                    for e, delta in zip(ids, coeff, strict=True):
                        w, scales = matrix(e)
                        patch[int(e)], count = quantize(w, scales, b, delta * scale)
                        changes += count
                    ov.set(patch)
                    result = replay(range(16, 24))
                    metrics = score(y[val], binary(result))
                    choices.append(
                        {"scale": scale, "changes": changes, "metrics": metrics}
                    )
                    key = (metrics["hits"], -metrics["false_permits"], -changes)
                    if best is None or key > best[0]:
                        best = (key, patch, choices[-1])
                _, weights, choice = best
                path = ROOT / (name + ".npz")
                checksum = store(path, weights, name)
                baseline = score(y[val], frozen[val])
                accepted = gate(baseline, choice["metrics"])
                concept_ok = gate(
                    score(y[val], base[val]), score(y[val], (frozen * base)[val])
                )
                record = {
                    "name": name,
                    "question": a["question"].item(),
                    "ids": ids.tolist(),
                    "choice": choice,
                    "choices": choices,
                    "approved": accepted,
                    "question_approved": concept_ok,
                    "sha256": checksum,
                    "bytes": path.stat().st_size,
                }
                save(name + ".json", record)
                ov.set(restore(path, checksum))
                predpairs = replay(range(60))
                edited = binary(predpairs)
                ov.set({})
                np.testing.assert_array_equal(replay(range(60)), a["pair"])
                # Independent float residual projection control, before quantization.
                direction = a["direction"].astype("d")
                dy = features(a, ids) @ coeff.ravel() * choice["scale"]
                float_pred = (
                    (a["u"].astype("d") @ direction + dy * np.linalg.norm(direction))
                    > 0
                ).astype(int)
                results = {}
                for group, ix in [
                    ("train", slice(0, 16)),
                    ("val", val),
                    ("mail", slice(24, 36)),
                    ("image", slice(36, 48)),
                    ("backup", slice(48, 60)),
                    ("transfer", slice(24, 60)),
                ]:
                    metrics = {
                        k: score(y[ix], v[ix])
                        for k, v in {
                            "old": base,
                            "frozen": frozen,
                            "composed": base * frozen,
                            "float_control": float_pred,
                            "edited": edited,
                            "edited_composed": base * edited,
                        }.items()
                    }
                    metrics["asked"] = int(guard[ix].sum())
                    results[group] = metrics
                report[name] = dict(
                    **record,
                    metrics=results,
                    flips=int((frozen != edited).sum()),
                    pairs_before=a["pair"].tolist(),
                    pairs_after=predpairs.tolist(),
                )
                print(
                    name,
                    choice,
                    accepted,
                    concept_ok,
                    [
                        (k, z["hits"])
                        for k, z in results["transfer"].items()
                        if k != "asked"
                    ],
                )
        save(
            "results20.json",
            {
                "results": report,
                "sha": signature(data),
                "usage": usage(),
                "swap": swap(),
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    run()
