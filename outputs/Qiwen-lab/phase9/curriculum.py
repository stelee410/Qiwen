"""Paired teaching compared to randomly ordered lessons, on the first transfer set."""

import json

import numpy as np
from bench import usage

from benchmark import Study
from consolidate import classify, lesson, nearest, train_lessons
from hierarchy import adapters
from syllabus import HERE


def run(ex):
    original = ex.key.copy()
    data = json.loads((HERE / "v18.json").read_text())
    items = {i: lesson(ex, i) for i in ex.pool}
    sets = ["fresh", "distractor"]
    target = ex.groups["fresh"] + ex.groups["distractor"]
    courses = []
    for seed in range(180, 185):
        order = (
            np.random.default_rng(seed)
            .permutation(np.array(ex.pool).reshape(-1, 4))
            .ravel()
            .tolist()
        )
        rounds = []
        for n in (4, 8, 12, 16, 24):
            ids = sorted(order[:n])
            head, model = train_lessons(ex.h[ids, 0], [items[i] for i in ids])
            ex.key = classify(head, ex.h[:, 0], original)
            out = ex.assess(adapters(model), sets)
            neighbors = nearest(ex.h, ids, ex.h[target])
            rounds.append(
                {
                    "n": n,
                    "rule": model[0]["kind"],
                    "learned": len(model[1]),
                    "hits": sum(out[k]["hits"] for k in sets),
                    "nearest": sum(
                        ex.rows[i]["want"] == ex.rows[j]["want"]
                        for i, j in zip(target, neighbors)
                    ),
                }
            )
        courses.append({"seed": seed, "order": order, "rounds": rounds})
    summary = []
    for random, group in zip(
        data["curve"][:5], zip(*(z["rounds"] for z in courses)), strict=True
    ):
        hits = [r["hits"] for r in group]
        summary.append(
            {
                "n": random["n"],
                "random": random["transfer"],
                "random_nearest": random["nearest"],
                "paired": sum(hits) / len(group),
                "spread": hits,
                "paired_nearest": sum(r["nearest"] for r in group) / len(group),
            }
        )
    print(summary)
    (HERE / "curriculum.json").write_text(
        json.dumps({"summary": summary, "courses": courses, "usage": usage()}, indent=2)
    )


if __name__ == "__main__":
    ex = Study()
    try:
        run(ex)
    finally:
        ex.rt.close()
