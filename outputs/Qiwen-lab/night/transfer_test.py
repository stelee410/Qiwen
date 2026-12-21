"""Locked complementary-prompt and old-panel replication on two local backends."""

import os
import signal
import sys
from pathlib import Path

import numpy as np
from bench import usage
from capture22 import read
from plastic22 import ZERO, Brain, fit, metrics

from common_night import WORK, check, get, log, npwrite, save, sha, stamp
from compare import indices, shutdown
from protect import four, protected_fit


def examples(seed):
    pairs = indices(seed)
    labels = get("stream.json")
    signals = get("signals.json")
    assert signals["tag"] == sha("stream.json")
    sources = {}
    for i in pairs:
        j = i // 100
        if j not in sources:
            path = WORK / f"signal{j:02}.npz"
            assert sha(path) == signals["hashes"][j]
            with np.load(path) as f:
                sources[j] = {k: f[k] for k in ("x", "p", "ids", "direction", "u")}
    z = {
        k: np.stack([sources[i // 100][k][i % 100] for i in pairs])
        for k in ("x", "p", "ids", "u")
    }
    z["direction"] = sources[pairs[0] // 100]["direction"]
    return z, np.array([labels[i]["y"] for i in pairs])


def matrix(z, support):
    ids = z["ids"]
    out = np.zeros((len(ids), len(support), 512), dtype="d")
    loc = np.full(len(ZERO), -1, dtype=int)
    loc[support] = np.arange(len(support))
    i, j = np.nonzero(loc[ids] >= 0)
    out[i, loc[ids[i, j]]] = z["x"][i, j].astype("d") * z["p"][i, j, None].astype("d")
    return out.reshape(len(ids), -1)


def solve(z, y, anchors, support):
    d = z["direction"].astype("d")
    u = z["u"].astype("d")
    target = (
        (2 * y - 1) * 5 * np.sqrt((u * u).mean(axis=1) + 1e-6) - u @ d
    ) / np.linalg.norm(d)
    xa = matrix(anchors, support)
    x = matrix(z, support)
    a = protected_fit(x, xa, target)
    out = ZERO.copy()
    out[support] = a.reshape(-1, 512)
    residue = float(np.abs(xa @ out[support].ravel()).max())
    assert residue < 1e-3 and np.isfinite(out).all()
    return out, {
        "support": support.tolist(),
        "residue": residue,
        "rank": int(np.linalg.matrix_rank(xa)),
    }


def trials(seed, m):
    z, y = examples(seed)
    stem = f"pair35-{seed}.npz"
    assert sha(stem) == get(f"fit35-{seed}.json")["digest"]
    with np.load(stem) as f:
        regular = f["a"]
    np.testing.assert_array_equal(fit(z, np.arange(len(y)), y), regular)
    m.use(ZERO)
    probes = [m.probe(r["question"], r["q"]) for r in read()["guard_dev"]]
    anchors = {k: np.stack([r[k] for r in probes]) for k in ("x", "p", "ids")}
    union = np.union1d(z["ids"], anchors["ids"])
    top = np.sort(np.argsort(np.linalg.norm(regular, axis=1))[-8:])
    protected, allinfo = solve(z, y, anchors, union)
    eight, sparseinfo = solve(z, y, anchors, top)
    return {"base": ZERO, "regular": regular, "protected": protected, "eight": eight}, {
        "protected": allinfo,
        "eight": sparseinfo,
    }


def panels():
    plan = get("polarity_plan.json")
    for tag, file in [
        ("sha", "polarity.json"),
        ("anchors", "../phase13/items.json"),
        ("stream", "stream.json"),
        ("blind", "blind.json"),
    ]:
        assert plan[tag] == sha(file)
    return {
        **get("polarity.json"),
        "blind": get("blind.json"),
        "guard": read()["guard"],
    }


def run(seed):
    check()
    dataset = panels()
    spec = get("polarity_plan.json")
    assert seed in spec["seeds"]
    meta = get(f"preserve-{seed}.json")["meta"]
    assert (
        meta["ix"]
        == indices(seed)
        == get(f"fit35-{seed}.json")["indices"]
        == get(f"fit4-{seed}.json")["indices"]
    )
    p4 = Path(f"cross4-{seed}.json")
    if not p4.exists():
        small = four(seed, meta, dataset)
        save(
            p4,
            {
                "seed": seed,
                "time": stamp(),
                "panel": spec["sha"],
                "results": small,
                "rollback": True,
                "digest": meta["digest"],
            },
        )
    small = get(p4)
    assert (
        small["rollback"]
        and small["panel"] == spec["sha"]
        and small["digest"] == meta["digest"]
    )
    m = Brain()
    try:
        weights, info = trials(seed, m)
        tails = {}
        direct = {}
        for k, rows in dataset.items():
            check()
            buf = [m.probe(r["question"], r["q"]) for r in rows]
            tails[k] = np.stack([v["tail"] for v in buf])
            direct[k] = [v["pair"].tolist() for v in buf]
        results = {}
        for arm, a in weights.items():
            check()
            m.use(a)
            results[arm] = {}
            for k, rows in dataset.items():
                scores = m.repeat(tails[k])
                if arm == "base":
                    assert scores == direct[k]
                else:
                    n = len(rows) if seed == spec["seeds"][0] else 2
                    assert scores[:n] == m.full(rows[:n])
                results[arm][k] = metrics(rows, scores)
            log("transfer35", seed, arm, *[v["hits"] for v in results[arm].values()])
        m.use(ZERO)
        for k in dataset:
            assert direct[k] == m.repeat(tails[k])
        for arm, prev in [("base", "base"), ("regular", "trained")]:
            for key in ("blind", "guard"):
                assert (
                    get(f"eval35-{seed}.json")["results"][prev][key]
                    == results[arm][key]
                )
        archive = Path(f"cross35-{seed}.npz")
        npwrite(archive, protected=weights["protected"], eight=weights["eight"])
        save(
            archive.with_suffix(".json"),
            {
                "seed": seed,
                "time": stamp(),
                "pid": os.getpid(),
                "memory": usage(),
                "panel": spec["sha"],
                "sha": sha(archive),
                "four": sha(p4),
                "results": results,
                "meta": info,
                "rollback": True,
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, shutdown)
    run(int(sys.argv[1]))
