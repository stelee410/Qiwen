"""Replay stored candidate traces without changing the old networks or outcomes."""

import json
from pathlib import Path
from learn import features, infer
from measure import read, write
from run import score, data
from twins import build


def frozen(row, src):
    if src == "first":
        t = row["trace"]
        return (
            (t["slot"], features(t["cos"], t["margins"]))
            if t["ctx"] == row["observed"]
            else (None, None)
        )
    if src == "extra":
        t = row["paths"]["main"]
        return (
            (t["event"], features(t["cos"], t["margins"]))
            if "event" in t
            else (None, None)
        )
    return row["event"], row["trace"].get("x")


def replay():
    units = read("learned/units.json")
    result = {}
    for src in ["first", "extra", "learned"]:
        rows = read(src + "/rows.json")
        groups = {}
        for r in rows:
            if r.get("split") == "dev":
                continue
            key = r["kind"]
            t = groups.setdefault(
                key,
                dict(
                    n=0,
                    original_hit=0,
                    original_error=0,
                    hit=0,
                    error=0,
                    defer=0,
                    diff=0,
                    eligible=0,
                ),
            )
            event, x = frozen(r, src)
            decision = {
                k: event if event is not None and infer(units[k], x) >= 0.5 else None
                for k in ["joint", "support"]
            }
            a = decision["joint"]
            if src == "first":
                old = r["arms"]["final"]
            elif src == "extra":
                old = r["paths"]["main"]["out"]
            else:
                old = r["pred"]["joint"]
                assert all(decision[k] == r["pred"][k] for k in decision)
            if old is not None:
                t["original_hit" if old == r["gold"] else "original_error"] += 1
            t["n"] += 1
            t["eligible"] += int(event is not None)
            t["diff"] += int(a != decision["support"])
            t["defer" if a is None else "hit" if a == r["gold"] else "error"] += 1
        result[src] = groups
    assert sum(g["n"] for groups in result.values() for g in groups.values()) == 672
    return result


if __name__ == "__main__":
    base = Path("audit/results")
    write("audit/replay.json", replay())
    rows, report = score(base)
    assert json.loads(json.dumps(rows)) == read(base / "rows.json")
    assert report == read(base / "summary.json")
    _, bank, queries, ctx, labels = build()
    new, new_q, new_c, new_l = data()
    assert (
        set(new + new_q).isdisjoint(bank + queries)
        and ctx == new_c
        and [list(v) for v in new_l] == labels
    )
    for i in range(0, len(rows), 4):
        true, rev, swap, shared = rows[i : i + 4]
        assert true["ctx"] == rev["ctx"] != swap["ctx"]
        assert true["query"] == swap["query"] and true["top"] == swap["top"]
        for row in [true, rev, swap, shared]:
            for k, j in row["pred"].items():
                if j is not None:
                    assert new_c[j] == row["ctx"]
                    if k != "vector":
                        assert j in row["top"]
    print("Replayed 672 previous decisions and 96 new ones.")
