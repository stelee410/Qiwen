"""Inference consumes one question, context and source. Only grade() sees targets."""

import json
import subprocess
import sys
from collections import defaultdict

import numpy as np
from learn import features, infer
from measure import read, sha, write
from recall import context_gate

from binding import Memory, compare, grammar, parse
from datasets import OLD

ARMS = (
    "previous",
    "retrieval",
    "plain",
    "qwen",
    "rules",
    "table",
    "flip",
    "vector",
    "main",
    "given",
    "given_plain",
)
UNIT = read(OLD / "learned/units.json")["joint"]


def extract_roles(folder, strings):
    file = folder / "raw.jsonl"
    with file.open("x") as out:
        subprocess.run(
            [sys.executable, "encode_rel.py"],
            input=json.dumps(sorted(strings)),
            text=True,
            stdout=out,
            check=True,
        )


def encode_bank(d, raw, folder, fit):
    roles = [parse(s, raw[s]) for s in d.bank]
    rows = [(*c, *(r or ("∅",) * 3)) for c, r in zip(d.ctx, roles, strict=True)]
    path = folder / (d.name + ".npz")
    if fit:
        m = Memory()
        for slot, row in zip(d.slots, rows, strict=True):
            m.write(slot, row)
        m.save(path)
        del m
    loaded = Memory.load(path)
    decoded = [loaded.reconstruct(s) for s in d.slots]
    if decoded != rows:
        raise ValueError("role reconstruction changed")
    contexts = [x[:2] for x in decoded]
    reconstructed = [x[2:] if x[2] != "∅" else None for x in decoded]
    return contexts, reconstructed, roles


def choose(cos, rank, ctx, observation, source):
    valid = [
        j for j, c in enumerate(ctx) if context_gate(c, observation, source) == "match"
    ]
    top = set(rank[:3].tolist())

    def best(ids, bias=0.0):
        return max(ids, key=lambda j: float(cos[j]) + bias * (j in top), default=None)

    return dict(
        retrieval=best([j for j in valid if j in top]),
        main=best(valid, 0.03),
        vector=best(valid),
    )


def plan_pairs(sets):
    pairs = set()
    for d in sets:
        for c in d.cases:
            picks = choose(d.cos[c.q], d.ranks[c.q], d.ctx, c.ctx, c.source)
            for j in [*picks.values(), c.anchor]:
                if j is not None:
                    pairs.add((d.bank[j], d.queries[c.q]))
    return sorted(pairs)


def scores_at(folder):
    pairs = read(folder / "pairs.json")
    scores = []
    for i in range(0, len(pairs), 180):
        f = folder if (folder / "check.npz").exists() else folder / str(i)
        assert sha(f / "check.npz") == read(f / "check.json")["sha"]
        with np.load(f / "check.npz") as z:
            scores.extend(z["scores"].tolist())
        if f == folder:
            break
    return dict(zip(map(tuple, pairs), scores, strict=True))


def votes_for(sets, folder, fit, history):
    votes = {}
    if history:
        for path in ("first", "extra", "learned", "audit/results"):
            votes.update(scores_at(OLD / path))
    needed = plan_pairs(sets)
    missed = [list(p) for p in needed if p not in votes]
    print("N pairs", len(needed), "additional", len(missed), flush=True)
    if fit:
        write(folder / "pairs.json", missed)
        for i in range(0, len(missed), 180):
            f = folder / str(i)
            f.mkdir()
            path = f / "check.npz"
            proc = subprocess.run(
                [sys.executable, "../v029/worker.py", "check", str(path)],
                input=json.dumps(missed[i : i + 180]),
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            )
            write(f / "check.json", dict(**json.loads(proc.stdout), sha=sha(path)))
    assert read(folder / "pairs.json") == missed
    votes.update(scores_at(folder))
    return votes


def evaluate_pair(d, q, j, raw, votes, stored, table):
    s, t = d.bank[j], d.queries[q]
    v = votes[s, t]
    x = features(d.cos[q, j], v)
    p = infer(UNIT, x)
    a, b = stored[j], parse(t, raw[t])
    flipped = (a[0], a[2], a[1]) if a else None
    verdicts = dict(
        main=compare(a, b),
        table=compare(table[j], b),
        flip=compare(flipped, b),
        rules=compare(grammar(s), grammar(t)),
        qwen=compare(parse(s, raw[s], False), parse(t, raw[t], False)),
    )
    return dict(
        j=j,
        record=s,
        observed_role=a,
        query_role=b,
        similarity=x[0],
        votes=v,
        score=p,
        relations=verdicts,
    )


def accept(t, method):
    if t is None:
        return None
    if method != "retrieval" and t["similarity"] < 0.15:
        return None
    if t["score"] < 0.5:
        return None
    if t["relations"].get(method) in ("reversed", "conflict"):
        return None
    return t["j"]


def infer_query(d, q, observation, source, raw, votes, memory):
    ctx, roles, table = memory
    picks = choose(d.cos[q], d.ranks[q], ctx, observation, source)
    trace = {
        arm: evaluate_pair(d, q, j, raw, votes, roles, table) if j is not None else None
        for arm, j in picks.items()
    }
    out = {}
    for arm in (
        "retrieval",
        "plain",
        "qwen",
        "rules",
        "table",
        "flip",
        "vector",
        "main",
    ):
        out[arm] = accept(
            trace.get(arm, trace["main"]), "main" if arm == "vector" else arm
        )
    return out, trace


def run_all(sets, folder, fit, history):
    raw = dict(map(json.loads, (folder / "raw.jsonl").read_text().splitlines()))
    assert set(raw) == {s for d in sets for s in d.bank + d.queries}
    votes = votes_for(sets, folder, fit, history)
    rows = []
    for d in sets:
        memory = encode_bank(d, raw, folder, fit)
        for c in d.cases:
            out, trace = infer_query(d, c.q, c.ctx, c.source, raw, votes, memory)
            out["previous"] = c.old if history else out["retrieval"]
            if c.anchor is not None:
                given = evaluate_pair(
                    d, c.q, c.anchor, raw, votes, memory[1], memory[2]
                )
                out.update(
                    given=accept(given, "main"), given_plain=accept(given, "plain")
                )
                trace["given"] = given
            rows.append(
                dict(
                    dataset=d.name,
                    kind=c.kind,
                    group=c.subgroup,
                    target=c.target,
                    query=d.queries[c.q],
                    observed=c.ctx,
                    source=c.source,
                    top=d.ranks[c.q, :3].tolist(),
                    trace=trace,
                    out=out,
                )
            )
    return rows


def summarize(rows, arm, first):
    groups = defaultdict(lambda: dict(hit=0, error=0, defer=0, n=0))
    for r in rows:
        if arm not in r["out"]:
            continue
        key = r["kind"]
        if r["group"] and key in ("person", "trip"):
            key += "_" + r["group"]
        y = r["out"][arm]
        t = groups[key]
        t["n"] += 1
        t["defer" if y is None else "hit" if y == r["target"] else "error"] += 1
    valid = None
    if arm not in ("given", "given_plain"):
        pos = "yes" if first else "true"
        neg = set(groups) - {pos, "fresh", "shared"}
        valid = 5 * groups[pos]["hit"] >= 4 * groups[pos]["n"] and all(
            20 * groups[k]["error"] <= groups[k]["n"] for k in neg
        )
    r = dict(counts=dict(groups), passed=valid)
    if not first:
        assert len(rows) == 96
        r["paired"] = sum(
            rows[i]["out"][arm] == rows[i]["target"] and rows[i + 1]["out"][arm] is None
            for i in range(0, len(rows), 4)
        )
    return r


def grade(rows):
    by_set = defaultdict(list)
    for row in rows:
        key = row["dataset"]
        by_set["first" if key.startswith("first") else key].append(row)
    return {
        k: {a: summarize(v, a, k == "first") for a in ARMS} for k, v in by_set.items()
    }


def save(rows, folder):
    write(folder / "rows.json", rows)
    report = grade(rows)
    write(folder / "summary.json", report)
    for name, arms in report.items():
        for a in (
            "previous",
            "main",
            "plain",
            "qwen",
            "rules",
            "given",
            "given_plain",
            "vector",
            "flip",
        ):
            t = arms[a]
            print(
                name,
                a,
                t["passed"],
                {
                    k: (s["hit"], s["error"])
                    for k, s in t["counts"].items()
                    if "_" not in k
                },
            )
