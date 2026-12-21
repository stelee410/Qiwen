"""Additional diagnostic after the official trial. Synthetic alternatives never enter memory."""

import json
import re
import subprocess
import sys
from pathlib import Path

from measure import read, sha, write

from binding import PATTERNS, compare, grammar, triple
from experiment import scores_at, summarize


def refine(sentence, raw):
    # Use the same active verb inventory for the passive voice.
    s = sentence.strip("。！？ ")
    if "被" in s:
        patient, rest = s.split("被", 1)
        marker = PATTERNS[-1][2].split("(?:")[1].split(")")[0]
        m = re.fullmatch(r"(.+?)(?:" + marker + r")了?", rest)
        if m:
            return triple("行为", m[1], patient)
    if raw is None:
        return grammar(sentence)
    kind, a, b = raw
    if kind == "变化":
        a = re.sub(r"(出发|启程|动身)$", "", a)
    return (kind, a, b)


def reverse(text, claim, relation):
    if not relation or relation[0] == "方位":
        return None
    _, a, b = relation
    if (
        a in b
        or b in a
        or not all(part in claim and text.count(part) == 1 for part in [a, b])
    ):
        return None
    return text.replace(a, "\0").replace(b, a).replace("\0", b)


def extract(r):
    t = r["trace"]["main"]
    if not t:
        return None, None, None
    a = refine(t["record"], t["observed_role"])
    b = refine(r["query"], t["query_role"])
    reason = compare(a, b)
    if (
        a
        and b
        and a[0] == b[0]
        and a[0] in ("变化", "传递", "先后")
        and len(set(a[1:]) & set(b[1:])) == 1
    ):
        reason = "conflict"
    return a, reason, reverse(t["record"], r["query"], a)


def evaluate(out, fit):
    groups = [Path("history"), Path("fresh/everyday"), Path("fresh/complex")]
    data = [row for f in groups for row in read(f / "rows.json")]
    pairs = sorted(
        {(inv, r["query"]) for r in data if (inv := extract(r)[2]) is not None}
    )
    if fit:
        out.mkdir()
        write(out / "pairs.json", pairs)
        write(
            out / "seal.json",
            {
                str(f): sha(f)
                for f in [
                    "counter.py",
                    "followup.md",
                    out / "pairs.json",
                    *[g / "rows.json" for g in groups],
                ]
            },
        )
        print("additional pairs", len(pairs), flush=True)
        for i in range(0, len(pairs), 180):
            dest = out / str(i)
            dest.mkdir()
            p = dest / "check.npz"
            job = subprocess.run(
                [sys.executable, "../v029/worker.py", "check", str(p)],
                input=json.dumps(pairs[i : i + 180]),
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            )
            write(dest / "check.json", dict(**json.loads(job.stdout), sha=sha(p)))
    for f, h in read(out / "seal.json").items():
        assert sha(f) == h
    scores = scores_at(out)
    assert sorted(scores) == pairs
    for r in data:
        t = r["trace"]["main"]
        rel, why, inv = extract(r)
        r["alt"] = inv
        r["correction"] = why
        r["updated_role"] = rel
        r["alt_votes"] = scores[inv, r["query"]] if inv else None
        lost = inv and sum(r["alt_votes"]) >= sum(t["votes"])
        r["out"]["corrected"] = (
            None if why in ("reversed", "conflict") else r["out"]["main"]
        )
        r["out"]["contrast"] = None if lost else r["out"]["main"]
        r["out"]["both"] = None if lost else r["out"]["corrected"]
    report = {}
    for name in ("first", "extra", "learned", "audit", "everyday", "complex"):
        rows = [r for r in data if r["dataset"].startswith(name)]
        report[name] = {
            a: summarize(rows, a, name == "first")
            for a in ("main", "corrected", "contrast", "both")
        }
    return report, [
        {
            k: r[k]
            for k in (
                "dataset",
                "kind",
                "query",
                "observed",
                "out",
                "alt",
                "alt_votes",
                "correction",
                "updated_role",
            )
        }
        for r in data
        if r["alt"] or r["out"]["main"] != r["out"]["both"]
    ]


if __name__ == "__main__":
    out = Path("counter")
    report, items = evaluate(out, True)
    write(out / "summary.json", report)
    write(out / "cases.json", items)
