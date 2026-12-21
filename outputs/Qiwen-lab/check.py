"""Recompute medians and paired comparisons from the sample files in this directory."""

import json
from pathlib import Path
from statistics import median


def read(name):
    return json.loads(Path(name + ".json").read_text())


slots = read("slots")
assert all(x["weights"] == 3010.87 and x["tokens"] == [[666, 80]] * 5 for x in slots)
print("auto slots", slots[0]["slots"])
for ctx in [8192, 32768]:
    for n in [1, 5]:
        group = [r for r in slots if (r["ctx"], r["requested"]) == (ctx, n)]
        assert len(group) == 3 and all(r["slots"] == n for r in group)
        print(
            ctx,
            n,
            "kv+state, warm, peak MiB",
            group[0]["kv"] + group[0]["recurrent"],
            median(r["warm"] for r in group),
            median(r["peak"] for r in group),
        )

rows = read("idle") + read("bounded")
for cap in (8192, 1024, 512, 0):
    group = [r for r in rows if r.get("cap", 0 if r["off"] else 8192) == cap]
    assert len(group) == 3 and all(len(r["rows"]) == 25 for r in group)
    print(
        cap,
        "MiB after 20:",
        median(r["rows"][19]["end"] for r in group),
        "5 prefill sum ms:",
        round(median(sum(t["tokens_ms"][2] for t in r["rows"][20:]) for r in group), 1),
        "reused tokens:",
        [[t["tokens_ms"][3] for t in r["rows"][20:]] for r in group],
    )

a = read("adapt")
assert a["rollback_exact"] and a["results"]["base"] == a["results"]["rollback"]
for name, outputs in a["results"].items():
    assert len(outputs) == len(a["tests"]) == 48
    scores = {
        g: sum(p == y for (group, q, y), p in zip(a["tests"], outputs) if g == group)
        for g in a["stats"][name]
    }
    assert scores == a["stats"][name]
    print(
        name,
        scores,
        "paired",
        sum(outputs[i] == "B" and outputs[i + 24] == "A" for i in range(12)),
        "correct",
        sum(scores.values()),
    )
