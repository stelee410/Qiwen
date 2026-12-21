"""Use archived feedback and unlabeled hidden vectors to route two expert states offline."""

import os
import sys
from pathlib import Path

import numpy as np
from bench import usage
from plastic22 import ZERO, Brain, metrics
from plastic22 import sha as ahash

from change_alarm import detect, feedback
from common_night import check, get, log, npwrite, save, sha, stamp


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def vector(tails):
    assert tails.dtype == np.uint16
    return (tails.astype(np.uint32) << 16).view(np.float32).reshape(len(tails), -1)


def prototypes(x, groups):
    x = unit(x)
    center = x.mean(0)
    means = np.stack([(x[groups == i] - center).mean(0) for i in range(5)])
    return center, unit(means)


def classify(x, center, means):
    return (unit(unit(x) - center) @ means.T).argmax(1).tolist()


def choose(method, ids, alerts):
    if method == "all":
        return [True] * len(ids)
    if method == "keep":
        return [False] * len(ids)
    assert method in ("rotate", "detected")
    targets = {(c + int(method == "rotate")) % 4 for _, c, k in alerts if k == "miss"}
    return [c in targets for c in ids]


def encode(m, rows):
    values = []
    for r in rows:
        check()
        values.append(m.probe(r["question"], r["q"]))
    return np.stack([v["tail"] for v in values]), [v["pair"].tolist() for v in values]


def teach(seed):
    name = f"driftinput-{seed}-01.json"
    assert sha(name) == get("drift_plan.json")["inputs"][name]
    lessons = [r for s in get(name)[:64] for r in s["rows"]]
    guard = get("../phase13/items.json")["guard_dev"]
    ids = np.array([r["group"] for r in lessons] + [4] * len(guard))
    assert np.bincount(ids).tolist() == [32] * 5
    return lessons + guard, ids


def run(seed):
    check()
    dest = Path(f"route-{seed}.json")
    spec = get("route_plan.json")
    assert not dest.exists() and seed in spec["seeds"]
    assert all(sha(k) == v for k, v in spec["inputs"].items())
    data = {**get("route_cases.json"), "guard": get("../phase13/items.json")["guard"]}
    rows, ids = teach(seed)
    m = Brain()
    try:
        m.use(ZERO)
        train, _ = encode(m, rows)
        center, means = prototypes(vector(train), ids)
        archive = {"train": train, "center": center, "means": means}
        factory = {}
        routes = {}
        scores = {}
        sources = {}
        for key, panel in data.items():
            tails, direct = encode(m, panel)
            archive[key] = tails
            routes[key] = classify(vector(tails), center, means)
            assert m.repeat(tails) == direct
            factory[key] = metrics(panel, direct)
        assert factory["guard"] == get("drift_ref.json")["results"]["guard"]
        checks = 0
        for i, b in enumerate(("start", "same", "flip0", "flip1", "flip2", "flip3")):
            check()
            path = Path(
                f"drift-{seed}-same-05.json"
                if b == "start"
                else f"drift-{seed}-{b}-10.json"
            )
            meta = get(path)
            assert sha(path.with_suffix(".npz")) == meta["sha"] and meta["plan"] == sha(
                "drift_plan.json"
            )
            sources[b] = meta["sha"]
            with np.load(path.with_suffix(".npz")) as f:
                weights = f["delta"]
            assert ahash(weights) == meta["trace"][-1]["hash"]
            m.use(weights)
            scores[b] = {}
            for key, panel in data.items():
                check()
                pairs = m.repeat(archive[key])
                if key == "guard":
                    assert pairs == meta["results"]["guard"]["scores"]
                else:
                    assert m.full(panel[2 * i : 2 * i + 2]) == pairs[2 * i : 2 * i + 2]
                    checks += 2
                scores[b][key] = pairs
            log("routed scores", seed, b)
        m.use(ZERO)
        assert all(m.repeat(archive[k]) == v["scores"] for k, v in factory.items())
        results = {}
        for b in ("same", "flip0", "flip1", "flip2", "flip3"):
            alerts = detect(feedback(seed, b))
            arms = {}
            for method in ("keep", "all", "rotate", "detected"):
                arm = {}
                for key, panel in data.items():
                    gate = choose(method, routes[key], alerts)
                    predicted = [
                        scores[b if use else "start"][key][j]
                        for j, use in enumerate(gate)
                    ]
                    arm[key] = metrics(panel, predicted)
                arms[method] = arm
            results[b] = {"alerts": alerts, "arms": arms}
        npwrite(dest.with_suffix(".npz"), **archive)
        save(
            dest,
            {
                "seed": seed,
                "time": stamp(),
                "pid": os.getpid(),
                "plan": sha("route_plan.json"),
                "sha": sha(dest.with_suffix(".npz")),
                "sources": sources,
                "factory": factory,
                "routes": routes,
                "results": results,
                "verified": checks,
                "rollback": True,
                "memory": usage(),
                "prototype_bytes": center.nbytes + means.nbytes,
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    run(int(sys.argv[1]))
