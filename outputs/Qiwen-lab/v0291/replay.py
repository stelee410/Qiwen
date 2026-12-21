"""Build the offline viewer from saved decisions. No calls to the model."""

import json
from pathlib import Path

from measure import read, write

files = ["history", "fresh/everyday", "fresh/complex", "transfer", "last"]
stats = read("last/final.json")
data = {k: [] for k in stats}
changes = {"main": [], "combined": []}
checks = iter(read("last/decisions.json"))
for folder in files:
    for r in read(folder + "/rows.json"):
        z = next(checks)
        assert all(
            r[k] == z[k]
            for k in ("dataset", "group", "kind", "target", "observed", "query")
        )
        group = r["dataset"]
        key = "first" if group.startswith("first") else group
        t = r["trace"]["main"]
        o = z["out"]
        assert o["main"] == r["out"]["main"]
        old, target = r["out"]["previous"], r["target"]
        for arm, worse in changes.items():
            if old == target and o[arm] != target:
                worse.append(
                    [group, r["query"], r["kind"], r["observed"], target, o[arm]]
                )
        data[key].append(
            dict(
                set=group,
                q=r["query"],
                k=r["kind"],
                ctx=r["observed"],
                truth=target,
                t=t,
                old=old,
                now=o["main"],
                pre=o["lesson"],
                learn=o["combined"],
                score=z["direction"],
                rivals=z["rivals"],
            )
        )
assert next(checks, None) is None
write("regressions.json", changes["main"])
write("final_regressions.json", changes["combined"])
for g, rows in data.items():
    for arm, field in [("main", "now"), ("lesson", "pre"), ("combined", "learn")]:
        for k, c in stats[g][arm]["counts"].items():
            if k.startswith(("person_", "trip_")):
                continue
            pairs = [(x[field], x["truth"]) for x in rows if x["k"] == k]
            assert c["n"] == len(pairs)
            assert c["hit"] == sum(a is not None and a == b for a, b in pairs)
            assert c["error"] == sum(a is not None and a != b for a, b in pairs)


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )


Path("index.html").write_text(
    Path("lab.html")
    .read_text()
    .replace("__DATA__", pack(data))
    .replace("__STATS__", pack(stats))
    .replace("__OMIT__", pack(read("omit_lesson.json")))
)
