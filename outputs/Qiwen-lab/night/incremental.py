"""One 35B update from the live residual of one pair. No replay store or optimizer state."""

import os
import sys
from pathlib import Path

import numpy as np
from bench import usage
from plastic22 import ZERO, Brain, fit, metrics
from plastic22 import sha as ahash

from common_night import check, get, log, npwrite, save, sha, stamp
from compare import indices
from transfer_test import matrix

PLAN = get("online_plan.json")


def curriculum(seed):
    assert sha("stream.json") == PLAN["stream"]
    data = get("stream.json")
    ix = indices(seed)
    schedule = []
    for t in range(64):
        g = t % 4
        position = t // 4
        reverse = bool((position + g + seed) % 2)
        begin = ix[g * 32 + 2 * position]
        schedule.append(
            {"id": begin // 2, "inverse": reverse, "rows": data[begin : begin + 2]}
        )
    return schedule


def split(seed):
    schedule = curriculum(seed)
    for part in (0, 1):
        path = Path(f"teaching-{seed}-{part}.json")
        half = schedule[32 * part : 32 * (part + 1)]
        if not path.exists():
            save(path, half)
        assert get(path) == half


def questions(step, mixed):
    for r in step["rows"]:
        rev = mixed and step["inverse"]
        yield {
            "question": PLAN["inverse"][r["group"]] if rev else r["question"],
            "q": r["q"],
            "y": r["y"] ^ int(rev),
        }


def update(weights, z, labels):
    # u already includes the current expert delta. Re-applying it here would double count.
    d = z["direction"].astype("d")
    u = z["u"].astype("d")
    residual = (
        (2 * np.asarray(labels) - 1) * 5 * np.sqrt((u * u).mean(axis=1) + 1e-6) - u @ d
    ) / np.linalg.norm(d)
    active = np.unique(z["ids"])
    x = matrix(z, active)
    gram = x @ x.T
    reg = PLAN["ridge"] * np.trace(gram) / 2
    coef = np.linalg.solve(gram + reg * np.eye(2), residual)
    change = PLAN["rate"] * (x.T @ coef).reshape(-1, 512)
    weights[active] += change.astype(np.float32)
    assert np.isfinite(weights).all()
    return {
        "ids": active.tolist(),
        "residual": residual.tolist(),
        "norm": float(np.linalg.norm(change)),
    }


def capture(m, rows):
    result = []
    for r in rows:
        check()
        result.append(m.probe(r["question"], r["q"]))
    return {
        k: np.stack([r[k] for r in result]) for k in ["ids", "p", "x", "u", "pair"]
    } | {"direction": m.direction}


def learn(m, weights, lessons, mixed):
    trace = []
    m.use(weights)
    for step in lessons:
        rows = list(questions(step, mixed))
        z = capture(m, rows)
        entry = update(weights, z, [r["y"] for r in rows])
        m.use(weights)
        trace.append(
            {
                **entry,
                "id": step["id"],
                "reverse": mixed and step["inverse"],
                "score": z["pair"].tolist(),
                "hash": ahash(weights),
            }
        )
    return trace


def checkpoint(seed, part):
    assert part in (0, 1)
    source = Path(f"teaching-{seed}-{part}.json")
    prefix = Path(f"online-{seed}-{part}.json")
    lessons = get(source)
    assert len(lessons) == 32
    panels = get("../phase13/items.json")
    probes = [
        v
        for k in ("transfer", "guard")
        for g in range(4)
        for v in [r for r in panels[k] if r["group"] == g][:4]
    ]
    assert len(probes) == 32
    m = Brain()
    try:
        weights = ZERO.copy()
        restored = None
        factory = m.full(probes)
        if part:
            prev = Path(f"online-{seed}-0.json")
            meta = get(prev)
            assert meta["pid"] != os.getpid() and meta["sha"] == sha(
                prev.with_suffix(".npz")
            )
            with np.load(prev.with_suffix(".npz")) as z:
                assert z.files == ["delta"]
                weights = z["delta"]
            assert ahash(weights) == meta["digest"]
            m.use(weights)
            restored = m.full(probes)
            log(
                "resume",
                seed,
                sum(a == b for a, b in zip(restored, meta["scores"], strict=True)),
            )
        trace = learn(m, weights, lessons, True)
        scores = m.full(probes)
        npwrite(prefix.with_suffix(".npz"), delta=weights)
        save(
            prefix,
            {
                "time": stamp(),
                "pid": os.getpid(),
                "seed": seed,
                "part": part,
                "sha": sha(prefix.with_suffix(".npz")),
                "digest": ahash(weights),
                "plan": sha("online_plan.json"),
                "lesson": sha(source),
                "trace": trace,
                "scores": scores,
                "restored": restored,
                "factory": factory,
                "memory": usage(),
            },
        )
        log("online", seed, part, len(trace), ahash(weights))
    finally:
        m.close()


def load(seed, part):
    p = Path(f"online-{seed}-{part}.json")
    meta = get(p)
    assert meta["sha"] == sha(p.with_suffix(".npz"))
    with np.load(p.with_suffix(".npz")) as f:
        return f["delta"], meta


def control(seed):
    lessons = curriculum(seed)
    assert (
        sha("online_panel.json") == PLAN["new"]
        and sha("../phase13/items.json") == PLAN["guard"]
    )
    data = {
        "novel": get("online_panel.json"),
        "guard": get("../phase13/items.json")["guard"],
    }
    initial, first = load(seed, 0)
    resumed, second = load(seed, 1)
    assert os.getpid() not in (first["pid"], second["pid"])
    m = Brain()
    try:
        continuous = ZERO.copy()
        trail = learn(m, continuous, lessons, True)
        direct = ZERO.copy()
        direct_steps = learn(m, direct, lessons, False)
        m.use(ZERO)
        allrows = [r for step in lessons for r in questions(step, True)]
        z = capture(m, allrows)
        batch = fit(z, np.arange(128), [r["y"] for r in allrows])
        del z
        path = Path(f"pair35-{seed}.npz")
        assert get(f"fit35-{seed}.json")["digest"] == sha(path)
        with np.load(path) as f:
            plain = f["a"]
        weights = {
            "base": ZERO,
            "half": initial,
            "resumed": resumed,
            "continuous": continuous,
            "direct": direct,
            "batch": plain,
            "mixed_batch": batch,
        }
        tails = {}
        scores = {}
        for k, rows in data.items():
            probes = [m.probe(r["question"], r["q"]) for r in rows]
            tails[k] = np.stack([v["tail"] for v in probes])
            scores[k] = [v["pair"].tolist() for v in probes]
        results = {}
        for arm, a in weights.items():
            check()
            m.use(a)
            results[arm] = {}
            for k, rows in data.items():
                pairs = m.repeat(tails[k])
                if arm == "base":
                    assert pairs == scores[k]
                if arm == "resumed":
                    assert pairs == m.full(rows)
                results[arm][k] = metrics(rows, pairs)
            log(
                "online control",
                seed,
                arm,
                results[arm]["novel"]["hits"],
                results[arm]["guard"]["hits"],
            )
        m.use(ZERO)
        assert all(m.repeat(tails[k]) == scores[k] for k in data)
        dest = Path(f"onlinecheck-{seed}.npz")
        npwrite(dest, direct=direct, continuous=continuous, mixed_batch=batch)
        save(
            dest.with_suffix(".json"),
            {
                "time": stamp(),
                "seed": seed,
                "pid": os.getpid(),
                "plan": sha("online_plan.json"),
                "sha": sha(dest),
                "memory": usage(),
                "results": results,
                "continuous": trail,
                "direct": direct_steps,
                "restored": first["scores"] == second["restored"],
                "exact": np.array_equal(continuous, resumed),
                "same_steps": first["trace"] + second["trace"] == trail,
                "rollback": True,
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    check()
    seed = int(sys.argv[1])
    assert seed in PLAN["seeds"]
    mode = int(sys.argv[2])
    if mode == 2:
        control(seed)
    else:
        checkpoint(seed, mode)
