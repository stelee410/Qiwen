"""Final held-out replication. Decode competitors only within one saved history."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from measure import read, sha, write

from binding import Memory
from counter import refine
from datasets import historical, later, newer
from education import direction, source
from experiment import extract_roles, run_all, save, summarize
from run import FILES, prepare


def materials():
    new = newer("last.txt", 29122)
    prior = source()
    seen = {s for g in historical() for s in g.bank + g.queries}
    for b, q, _, _ in [*prepare().values(), prior]:
        seen.update(b + q)
    assert set(new[0] + new[1]).isdisjoint(seen)
    return new


def normalize(t):
    if t is None or t[0] == "∅":
        return None
    k, a, b = t
    if k == "变化":
        a = re.sub(r"(?:出发|流|坐车|乘车|动身|启程)$", "", a)
    return (k, a, b) if a and b else None


def names_both(t, q):
    return bool(
        t
        and t[0] != "方位"
        and t[1] not in t[2]
        and t[2] not in t[1]
        and t[1] in q
        and t[2] in q
    )


def final_decide(q, trace, main, plain, w, roles):
    # Use only the current query, the two live decisions and the decoded ledger.
    selected = normalize(trace["observed_role"]) if trace else None
    rivals = (
        [i for i, v in enumerate(roles) if names_both(v, q)]
        if trace and not names_both(selected, q)
        else []
    )
    p = (
        direction(w, q, normalize(refine(trace["record"], trace["observed_role"])))
        if trace
        else None
    )
    active = p is not None and abs(p) >= 0.45
    taught = (plain if p > 0 else None) if active else main
    inverted = (plain if p < 0 else None) if active else main
    out = dict(
        main=main,
        conflict=None if rivals else main,
        lesson=taught,
        combined=None if rivals else taught,
        inverted=None if rivals else inverted,
    )
    return out, rivals, p


def evaluate(root):
    for f, h in read(root / "seal.json").items():
        assert sha(f) == h
    w = np.load("transfer/learner.npy")
    data = prepare()
    packs = [
        (Path("history"), historical()),
        *[
            (Path("fresh") / n, [later(n, Path("fresh") / n, v)])
            for n, v in data.items()
        ],
        (Path("transfer"), [later("transfer", Path("transfer"), source())]),
        (root, [later("last", root, materials())]),
    ]
    rows = []
    report = {}
    for folder, groups in packs:
        maps = {}
        for d in groups:
            m = Memory.load(folder / (d.name + ".npz"))
            maps[d.name] = [normalize(m.reconstruct(slot)[2:]) for slot in d.slots]
        for r in read(folder / "rows.json"):
            out, rivals, p = final_decide(
                r["query"],
                r["trace"]["main"],
                r["out"]["main"],
                r["out"]["plain"],
                w,
                maps[r["dataset"]],
            )
            rows.append(
                dict(
                    dataset=r["dataset"],
                    kind=r["kind"],
                    group=r["group"],
                    target=r["target"],
                    query=r["query"],
                    observed=r["observed"],
                    out=out,
                    rivals=rivals,
                    direction=p,
                )
            )
    for name in [
        "first",
        "extra",
        "learned",
        "audit",
        "everyday",
        "complex",
        "transfer",
        "last",
    ]:
        part = [r for r in rows if r["dataset"].startswith(name)]
        report[name] = {k: summarize(part, k, name == "first") for k in part[0]["out"]}
    return report, rows


def start(root):
    bank, qs, _, labels = materials()
    root.mkdir()
    write(
        root / "seal.json",
        {
            str(k): sha(k)
            for k in [
                *FILES,
                "counter.py",
                "education.py",
                "lessons.txt",
                "transfer.txt",
                "transfer/learner.npy",
                "final_run.py",
                "final.md",
                "last.txt",
            ]
        },
    )
    subprocess.run(
        [sys.executable, "../v029/twin_train.py", str(root)],
        input=json.dumps([bank, labels, qs]),
        text=True,
        check=True,
    )
    extract_roles(root, set(bank + qs))
    save(run_all([later("last", root, materials())], root, True, False), root)
    report, rows = evaluate(root)
    write(root / "final.json", report)
    write(root / "decisions.json", rows)


if __name__ == "__main__":
    start(Path(sys.argv[1]))
