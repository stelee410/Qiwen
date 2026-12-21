"""Change only the number of resident expert slots during actual 35B online updates."""

import os
import sys
import time
from pathlib import Path

from bench import diff, usage
from plastic22 import ZERO, metrics

from common_night import check, get, log, npwrite, save, sha, stamp
from extra import Sized
from incremental import curriculum, learn


def jobs():
    return [
        (seed, slots)
        for seed, sequence in [
            (39, (128, 86, 56)),
            (40, (86, 56, 128)),
            (41, (56, 128, 86)),
        ]
        for slots in sequence
    ]


def inputs():
    return {
        name: sha(name)
        for name in [
            "online_plan.json",
            "online_panel.json",
            "stream.json",
            "../phase13/items.json",
            "incremental.py",
            "capacity.py",
            *[f"onlinecheck-{seed}.json" for seed in (39, 40, 41)],
        ]
    }


def freeze():
    path = Path("capacity_plan.json")
    assert not path.exists()
    save(
        path,
        {
            "time": stamp(),
            "schedule": jobs(),
            "inputs": inputs(),
            "chunk": 7,
            "protocol": "One process with 35B per run. Zero initial delta, identical 4 warm-up items then 64 mixed online updates. Matched seeds across cache budgets, rotated order. Test 64 complementary and 48 old questions with full forward passes. Timing excludes warmup and test. No selection. Diagnostic comparison only against existing chunk-16 controls.",
            "criterion": "With chunk=7, all three schedules must exactly match at each weight hash, raw training score and final test score across capacities. Report peak physical footprint and elapsed training seconds independently, including whether each process remains below 8 GiB.",
        },
    )


def run(seed, slots):
    check()
    plan = get("capacity_plan.json")
    assert inputs() == plan["inputs"] and [seed, slots] in plan["schedule"]
    dst = Path(f"capacity-{seed}-{slots}.json")
    assert not dst.exists()
    rows = curriculum(seed)
    prior = get(f"onlinecheck-{seed}.json")
    assert [x["id"] for x in rows] == [x["id"] for x in prior["continuous"]]
    panel = {
        "novel": get("online_panel.json"),
        "guard": get("../phase13/items.json")["guard"],
    }
    m = Sized(slots)
    try:
        m.chunk = plan["chunk"]
        m.use(ZERO)
        warm = get("../phase13/items.json")["guard_dev"][:4]
        factory = m.full(warm)
        weights = ZERO.copy()
        before = m.store.stats()
        start = time.perf_counter()
        trace = learn(m, weights, rows, True)
        seconds = time.perf_counter() - start
        stats = diff(m.store.stats(), before)
        learned = usage()
        results = {}
        for k, group in panel.items():
            check()
            scores = []
            for row in group:
                check()
                scores.extend(m.full([row]))
            results[k] = metrics(group, scores)
        m.use(ZERO)
        reset = m.full(warm)
        mem = usage()
        npwrite(dst.with_suffix(".npz"), delta=weights)
        save(
            dst,
            {
                "time": stamp(),
                "seed": seed,
                "slots": slots,
                "chunk": m.chunk,
                "pid": os.getpid(),
                "plan": sha("capacity_plan.json"),
                "sha": sha(dst.with_suffix(".npz")),
                "trace": trace,
                "seconds": seconds,
                "stats": stats,
                "training_memory": learned,
                "memory": mem,
                "results": results,
                "factory": factory,
                "reset": reset,
            },
        )
        log(
            "capacity",
            seed,
            slots,
            round(seconds, 2),
            round(mem["peak_physical"] / 2**30, 3),
            trace[-1]["hash"],
        )
    finally:
        m.close()


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
