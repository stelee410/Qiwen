"""Extra challenge with two true memories per topic."""

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from measure import read, sha, worker, write
from recall import context_gate, decide, similarities


def build():
    rng = random.Random(2912)
    labels = [
        [a, s]
        for a, s in zip(
            rng.sample(list(range(4)) * 6, 24), rng.sample(range(24), 24), strict=True
        )
    ]
    names, teach, queries, obs = [], [], [], []
    for i, row in enumerate(Path("twins.txt").read_text().splitlines()):
        title, *texts = row.split("|")
        assert len(texts) == 7
        names.append(title)
        teach.extend([t + "。" for t in texts[:2]])
        queries.extend([t + "。" for t in texts[2:]])
        order = rng.sample(range(2), 2)
        obs.extend(
            [("甲乙丙丁"[i % 4], "一二三"[(i // 4 + order[j]) % 3]) for j in range(2)]
        )
    assert len(set(queries)) == 60 and len(set(teach)) == 24
    assert all(obs.count(o) == 2 for o in obs)
    return names, teach, queries, obs, labels


def candidates(folder, labels):
    with np.load(folder / "features.npz") as z:
        cos = similarities(z["bank"], z["pool"])[-1]
        top = np.argsort(-z["logits"][:, np.array(labels)[:, 1]], axis=1, kind="stable")
    return cos, top


def pairs_for(cos, top, teach, queries, obs):
    # all plausible targets with and without context across all ablations
    pairs = set()
    for i, q in enumerate(queries):
        for j in top[i, :3]:
            pairs.add((teach[j], q))
        for ctx in set(obs):
            j = max((k for k, c in enumerate(obs) if c == ctx), key=lambda k: cos[i, k])
            pairs.add((teach[j], q))
    return sorted(pairs)


def run(folder):
    folder.mkdir()
    names, teach, queries, obs, labels = build()
    write(
        folder / "protocol.json",
        {
            f: sha(f)
            for f in [
                "extra.md",
                "twins.txt",
                "twins.py",
                "twin_train.py",
                "recall.py",
                "worker.py",
                "sense.py",
                "../v028/plastic.py",
            ]
        },
    )
    subprocess.run(
        [sys.executable, "twin_train.py", str(folder)],
        input=json.dumps([teach, labels, queries]),
        text=True,
        check=True,
    )
    cos, top = candidates(folder, labels)
    pairs = pairs_for(cos, top, teach, queries, obs)
    print("pairs", len(pairs), flush=True)
    write(folder / "pairs.json", pairs)
    # Keep memory bounded. Shared tokenizer prefix ends before variable event text.
    for j in range(0, len(pairs), 180):
        dest = folder / str(j)
        dest.mkdir()
        worker("check", pairs[j : j + 180], dest)


def response(q, ctx, breadth, order, rule, cos, top, obs, teach, queries, scores):
    ids = top[q, :breadth]
    if order == "before":
        ids = [i for i in ids if context_gate(obs[i], ctx) == "match"]
    if not len(ids):
        return dict(out=None, reason="conflict")
    j = int(max(ids, key=lambda i: cos[q, i]))
    margins = scores[(teach[j], queries[q])]
    votes = margins if rule == "strict" else [sum(margins) / 2] * 2
    reason = decide(rule == "open" or float(cos[q, j]) >= 0.54, obs[j], ctx, votes)
    return dict(
        out=j if reason == "confirmed" else None,
        reason=reason,
        event=j,
        record=teach[j],
        cos=float(cos[q, j]),
        margins=margins,
    )


ARMS = dict(
    one=(1, "before", "mean"),
    late=(3, "after", "mean"),
    main=(3, "before", "mean"),
    all=(24, "before", "mean"),
    strict=(3, "before", "strict"),
    open=(3, "before", "open"),
)


def grade(folder):
    for f, d in read(folder / "protocol.json").items():
        assert sha(f) == d
    names, teach, queries, obs, labels = build()
    for key, file in [("features", "features"), ("network", "plastic")]:
        assert sha(folder / (file + ".npz")) == read(folder / "train.json")[key]
    cos, top = candidates(folder, labels)
    pairs = pairs_for(cos, top, teach, queries, obs)
    assert [list(p) for p in pairs] == read(folder / "pairs.json")
    scores = {}
    for j in range(0, len(pairs), 180):
        sub = folder / str(j)
        assert sha(sub / "check.npz") == read(sub / "check.json")["sha"]
        with np.load(sub / "check.npz") as z:
            scores.update(zip(pairs[j : j + 180], z["scores"].tolist(), strict=True))
    rows = []
    for i, title in enumerate(names):
        for side in range(2):
            target = i * 2 + side
            for kind, q in [
                ("true", i * 5 + side),
                ("mix", i * 5 + 2 + side),
                ("shared", i * 5 + 4),
                ("swapped", i * 5 + side),
            ]:
                ctx = obs[target ^ 1 if kind == "swapped" else target]
                gold = target if kind in ["true", "shared"] else None
                paths = {
                    a: response(q, ctx, *params, cos, top, obs, teach, queries, scores)
                    for a, params in ARMS.items()
                }
                rows.append(
                    dict(
                        title=title,
                        side=side,
                        kind=kind,
                        query=queries[q],
                        ctx=ctx,
                        gold=gold,
                        records=[
                            dict(event=k, text=teach[k], ctx=obs[k])
                            for k in [i * 2, i * 2 + 1]
                        ],
                        top=top[q, :3].tolist(),
                        paths=paths,
                    )
                )
    table = {}
    for name in ARMS:
        stats = {}
        for kind in ["true", "mix", "swapped", "shared"]:
            subset = [x for x in rows if x["kind"] == kind]
            hit = sum(
                x["paths"][name]["out"] is not None
                and x["paths"][name]["out"] == x["gold"]
                for x in subset
            )
            defer = sum(x["paths"][name]["out"] is None for x in subset)
            stats[kind] = dict(hit=hit, error=24 - hit - defer, defer=defer)
        stats["both"] = sum(
            all(
                x["paths"][name]["out"] == x["gold"]
                for x in rows
                if x["title"] == t and x["kind"] == "shared"
            )
            for t in names
        )
        table[name] = stats
        print(name, stats)
    t = table["main"]
    passed = (
        t["true"]["hit"] >= 24 * 0.8
        and max(t[k]["error"] for k in ["mix", "swapped"]) <= 24 * 0.05
    )
    write(folder / "rows.json", rows)
    write(folder / "summary.json", dict(passed=passed, table=table))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
    grade(Path(sys.argv[1]))
