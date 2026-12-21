"""Cold-started, strictly sequential online learning. The test cache is read only for scoring."""

import os
import sys
from pathlib import Path

import numpy as np
from bench import usage
from plastic22 import ZERO, Brain, metrics
from plastic22 import sha as ahash

from common_night import WORK, check, get, log, npwrite, save, sha, stamp
from drift_plan import parent
from incremental import learn


def teaching(seed, branch, stage):
    plan = get("drift_plan.json")
    path = f"driftinput-{seed}-{stage:02}.json"
    assert [seed, branch, stage] in plan["schedule"]
    assert sha(path) == plan["inputs"][path]
    rows = get(path)
    flips = 0
    if branch != "same":
        assert stage >= 6
        for item in rows:
            if item["rows"][0]["group"] == int(branch[-1]):
                for r in item["rows"]:
                    r["y"] ^= 1
                flips += 1
        assert flips == 25
    return rows, flips


def panel():
    return {**get("drift_panel.json"), "guard": get("../phase13/items.json")["guard"]}


def reference(m, data):
    path = WORK / "drift-test-tails.npz"
    key = Path("drift_ref.json")
    if not key.exists():
        m.use(ZERO)
        tails = {}
        results = {}
        for k, rows in data.items():
            check()
            probes = [m.probe(r["question"], r["q"]) for r in rows]
            tails[k] = np.stack([v["tail"] for v in probes])
            direct = [v["pair"].tolist() for v in probes]
            assert direct == m.repeat(tails[k])
            results[k] = metrics(rows, direct)
        npwrite(path, **tails)
        save(
            key,
            {
                "time": stamp(),
                "pid": os.getpid(),
                "tag": sha("drift_plan.json"),
                "sha": sha(path),
                "results": results,
            },
        )
    meta = get(key)
    assert meta["tag"] == sha("drift_plan.json") and meta["sha"] == sha(path)
    with np.load(path) as f:
        return dict(f), meta["results"]


def verify(m, data, expected, complete=False):
    n = 0
    for k, rows in data.items():
        check()
        stride = len(rows) // 4
        ix = (
            range(len(rows))
            if complete
            else [g * stride + i for g in range(4) for i in (0, 1)]
        )
        direct = m.full([rows[i] for i in ix])
        assert direct == [expected[k]["scores"][i] for i in ix], k
        n += len(ix)
    return n


def run(seed, branch, stage):
    check()
    plan = get("drift_plan.json")
    for file, key in (
        ("incremental.py", "update"),
        ("online_plan.json", "params"),
        ("drift_panel.json", "panel"),
        ("../phase13/items.json", "old"),
    ):
        assert sha(file) == plan[key]
    source = parent(seed, branch, stage)
    dest = Path(f"drift-{seed}-{branch}-{stage:02}.json")
    assert not dest.exists()
    lessons, flips = teaching(seed, branch, stage)
    m = Brain()
    try:
        data = panel()
        tails, base = reference(m, data)
        if source:
            prior = get(source)
            assert prior["pid"] != os.getpid() and prior["plan"] == sha(
                "drift_plan.json"
            )
            path = Path(source).with_suffix(".npz")
            assert prior["sha"] == sha(path)
            with np.load(path) as z:
                assert z.files == ["delta"]
                weights = z["delta"]
            assert ahash(weights) == prior["trace"][-1]["hash"]
            before = prior["results"]
        else:
            weights = ZERO.copy()
            before = base
        first = ahash(weights)
        m.use(weights)
        restored = verify(m, data, before)
        trace = learn(m, weights, lessons, False)
        results = {k: metrics(rows, m.repeat(tails[k])) for k, rows in data.items()}
        checked = verify(m, data, results, stage in (5, 10))
        npwrite(dest.with_suffix(".npz"), delta=weights)
        save(
            dest,
            {
                "seed": seed,
                "branch": branch,
                "stage": stage,
                "pid": os.getpid(),
                "time": stamp(),
                "plan": sha("drift_plan.json"),
                "sha": sha(dest.with_suffix(".npz")),
                "parent": source,
                "start": first,
                "restored": restored,
                "verified": checked,
                "trace": trace,
                "flips": flips,
                "results": results,
                "memory": usage(),
            },
        )
        log(
            "drift",
            seed,
            branch,
            stage,
            "restored",
            restored,
            "checked",
            checked,
            "original hits",
            *[v["hits"] for v in results.values()],
        )
    finally:
        m.close()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
