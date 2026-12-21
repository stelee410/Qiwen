"""Run from v029. All outputs live in a fresh subdirectory."""

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from learn import features, infer
from measure import read, sha, worker, write
from twins import candidates

sources = [
    "audit/new.txt",
    "audit/plan.md",
    "audit/run.py",
    "learned/units.json",
    "twin_train.py",
    "worker.py",
    "sense.py",
    "twins.py",
    "learn.py",
    "recall.py",
    "../v028/plastic.py",
]


def data():
    rng = random.Random(2912)
    labels = list(
        zip(rng.sample(list(range(4)) * 6, 24), rng.sample(range(24), 24), strict=True)
    )
    bank, qs, ctx = [], [], []
    for i, row in enumerate(Path("audit/new.txt").read_text().splitlines()):
        _, *items = row.split("|")
        assert len(items) == 7
        bank.extend(s + "。" for s in items[:2])
        qs.extend(s + "。" for s in items[2:])
        ctx.extend(
            [
                ("甲乙丙丁"[i % 4], "一二三"[(i // 4 + j) % 3])
                for j in rng.sample(range(2), 2)
            ]
        )
    assert len(set(bank + qs)) == 84 and all(ctx.count(x) == 2 for x in ctx)
    assert set(bank + qs).isdisjoint(
        {
            x + "。"
            for row in Path("twins.txt").read_text().splitlines()
            for x in row.split("|")
        }
    )
    return bank, qs, ctx, labels


def probes(ctx):
    for i in range(24):
        q = i // 2 * 5
        for kind, k, j in [
            ("true", q + i % 2, i),
            ("reverse", q + 2 + i % 2, i),
            ("swapped", q + i % 2, i ^ 1),
            ("shared", q + 4, i),
        ]:
            yield i, kind, k, ctx[j]


def select(cos, rank, ctx, observed):
    def choose(ids):
        return max(
            (int(j) for j in ids if ctx[j] == observed),
            key=lambda j: cos[j],
            default=None,
        )

    best = int(max(rank[:3], key=lambda j: cos[j]))
    return {
        "early": choose(rank[:3]),
        "late": choose([best]),
        "vector": choose(range(24)),
    }


def run(out):
    out.mkdir()
    bank, qs, ctx, labels = data()
    write(out / "lock.json", {s: sha(s) for s in sources})
    subprocess.run(
        [sys.executable, "twin_train.py", str(out)],
        input=json.dumps([bank, labels, qs]),
        text=True,
        check=True,
    )
    cos, rank = candidates(out, labels)
    pairs = sorted(
        {
            (bank[j], qs[q])
            for _, _, q, c in probes(ctx)
            for j in select(cos[q], rank[q], ctx, c).values()
            if j is not None
        }
    )
    write(out / "pairs.json", pairs)
    worker("check", pairs, out)
    write(out / "files.json", {p.name: sha(p) for p in out.iterdir()})


def score(out):
    for f, d in read(out / "lock.json").items():
        assert sha(f) == d
    for f, d in read(out / "files.json").items():
        assert sha(out / f) == d
    bank, qs, ctx, labels = data()
    units = read("learned/units.json")
    cos, rank = candidates(out, labels)
    with np.load(out / "check.npz") as z:
        scores = dict(
            zip(map(tuple, read(out / "pairs.json")), z["scores"].tolist(), strict=True)
        )
    rows = []
    for i, kind, q, c in probes(ctx):
        trace = {}
        pred = {}
        selected = select(cos[q], rank[q], ctx, c)
        for path in ["joint", "support", "fixed", "late", "vector"]:
            j = selected.get(path, selected["early"])
            pred[path] = None
            if j is None:
                continue
            votes = scores[(bank[j], qs[q])]
            x = features(cos[q, j], votes)
            passes = (
                x[0] >= 0.54 and x[1] > 0
                if path == "fixed"
                else infer(units["support" if path == "support" else "joint"], x) >= 0.5
            )
            trace[path] = dict(event=j, record=bank[j], votes=votes, features=x)
            if passes:
                pred[path] = j
        rows.append(
            dict(
                episode=i,
                kind=kind,
                ctx=c,
                query=qs[q],
                gold=i if kind in ("true", "shared") else None,
                top=rank[q, :3].tolist(),
                pred=pred,
                trace=trace,
            )
        )
    report = {}
    for key in rows[0]["pred"]:
        r = {}
        for kind in ("true", "reverse", "swapped", "shared"):
            sub = [a for a in rows if a["kind"] == kind]
            assert len(sub) == 24
            hit = sum(
                a["pred"][key] is not None and a["pred"][key] == a["gold"] for a in sub
            )
            defer = sum(a["pred"][key] is None for a in sub)
            r[kind] = dict(hit=hit, error=24 - hit - defer, defer=defer)
        r["paired"] = sum(
            rows[j]["pred"][key] == rows[j]["gold"] and rows[j + 1]["pred"][key] is None
            for j in range(0, 96, 4)
        )
        r["diff_joint"] = sum(a["pred"][key] != a["pred"]["joint"] for a in rows)
        r["passed"] = (
            r["true"]["hit"] >= 20
            and max(r["reverse"]["error"], r["swapped"]["error"]) <= 1
        )
        report[key] = r
    return rows, report


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    run(folder)
    rows, report = score(folder)
    write(folder / "rows.json", rows)
    write(folder / "summary.json", report)
    print(report)
