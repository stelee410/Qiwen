"""The coordinator builds synthetic cases and external grading targets."""

import random
from collections import namedtuple
from contextlib import chdir
from pathlib import Path
from runpy import run_path

import numpy as np
from measure import read
from prepare import QUERIES, SCENES, mapping
from recall import similarities
from score import contexts, controls
from twins import build, candidates

audit_data = run_path("../v029/audit/run.py")["data"]

OLD = Path("../v029")
Case = namedtuple(
    "Case", "q ctx kind target anchor old source subgroup", defaults=("local", None)
)
Set = namedtuple("Set", "name bank ctx slots queries cos ranks cases")


def newer(file, seed):
    rng = random.Random(seed)
    labels = list(
        zip(rng.sample(list(range(4)) * 6, 24), rng.sample(range(24), 24), strict=True)
    )
    bank, queries, ctx = [], [], []
    rows = Path(file).read_text().splitlines()
    assert len(rows) == 12
    for i, row in enumerate(rows):
        _, *parts = row.split("|")
        assert len(parts) == 7
        bank.extend(x + "。" for x in parts[:2])
        queries.extend(x + "。" for x in parts[2:])
        ctx.extend(
            [
                ("甲乙丙丁"[i % 4], "一二三"[(i // 4 + j) % 3])
                for j in rng.sample(range(2), 2)
            ]
        )
    assert len(set(bank + queries)) == 84 and all(ctx.count(c) == 2 for c in ctx)
    return bank, queries, ctx, labels


def first():
    with chdir(OLD):
        slots = mapping()
    ctx = contexts(slots)
    bank = [s[1] for s in SCENES]
    folder = OLD / "first"
    with np.load(folder / "query.npz") as q, np.load(folder / "teach.npz") as t:
        cos = similarities(t["pool"], q["pool"])[-1]
        logits = q["logits"]
    rows = read(folder / "rows.json")
    for r in range(6):
        cases = []
        for i, row in enumerate(rows[r * 120 : (r + 1) * 120]):
            assert QUERIES[i] == row["query"]
            anchor = i // 5
            assert bank[anchor] == row["original"]
            if row["split"] == "dev":
                continue
            kind = row["kind"]
            for mode, c in {
                **controls(tuple(row["observed"])),
                "external": tuple(row["observed"]),
            }.items():
                k = kind if mode == "match" else mode
                gold = anchor if mode == "match" and kind in ("yes", "fresh") else None
                orig = row["arms"]["final" if mode == "match" else mode]
                old = None if orig is None else int(np.where(slots[r] == orig)[0][0])
                cases.append(
                    Case(
                        i,
                        c,
                        k,
                        gold,
                        anchor if k in ("yes", "no", "fresh", "foil", "far") else None,
                        old,
                        "cloud" if mode == "external" else "local",
                        kind,
                    )
                )
        ranks = np.argsort(-logits[r][:, slots[r]], axis=1, kind="stable")
        yield Set(
            "first" + str(r),
            bank,
            [ctx[r][i] for i in slots[r]],
            slots[r].tolist(),
            QUERIES,
            cos,
            ranks,
            cases,
        )


def later(name, folder=None, inputs=None):
    if name in ("extra", "learned", "audit"):
        with chdir(OLD):
            bank, queries, ctx, labels = (
                build()[1:] if name != "audit" else audit_data()
            )
        if name == "learned":
            queries = [
                t + "。"
                for row in (OLD / "blind.txt").read_text().splitlines()
                for t in row.split("|")
            ]
            with (
                np.load(OLD / "extra/features.npz") as b,
                np.load(OLD / "learned/blind.npz") as z,
            ):
                cos = similarities(b["bank"], z["pool"])[-1]
                rank = np.argsort(
                    -z["logits"][:, np.array(labels)[:, 1]], axis=1, kind="stable"
                )
        folder = OLD / ("audit/results" if name == "audit" else name)
        prev = read(folder / "rows.json")
    else:
        bank, queries, ctx, labels = inputs
        prev = None
    if name != "learned":
        cos, rank = candidates(folder, labels)
    cases = []
    neg = {"extra": "mix", "learned": "changed"}.get(name, "reverse")
    for i in range(24):
        start = i // 2 * 5
        for k, q, j in [
            ("true", start + i % 2, i),
            (neg, start + i % 2 + 2, i),
            ("shared", start + 4, i),
            ("swapped", start + i % 2, i ^ 1),
        ]:
            orig = None
            if prev is not None:
                (row,) = [
                    v
                    for v in prev
                    if v["kind"] == k
                    and v["query"] == queries[q]
                    and tuple(v["ctx"]) == ctx[j]
                ]
                orig = (
                    row["paths"]["main"]["out"]
                    if name == "extra"
                    else row["pred"]["joint"]
                )
                assert row["top"] == rank[q, :3].tolist()
            target = i if k in ("true", "shared") else None
            if prev is not None:
                assert target == row["gold"]
            cases.append(
                Case(q, ctx[j], k, target, i if k in ("true", neg) else None, orig)
            )
    return Set(name, bank, ctx, [int(a[1]) for a in labels], queries, cos, rank, cases)


def historical():
    return [*first(), *(later(n) for n in ("extra", "learned", "audit"))]
