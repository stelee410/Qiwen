"""Audit raw native, routing and device measurements offline. No model loaded."""

from pathlib import Path
import json
import statistics
from contexts import test, controls, train


def load(name):
    return json.loads(Path(name + ".json").read_text())


def pipeline(name):
    r = load(name)
    target = r.get("expected") or [
        dict(
            q=t["q"],
            key=t["domain"],
            name=t["want"],
            args={k: t[k] for k in ("action", "day", "time")},
        )
        for t in test()
    ]
    rows = r["rows"]
    n = len(target)
    if name == "hybrid":
        assert [t["q"] for t in rows[n:]] == controls()
    assert len(rows) == n + (16 if name == "hybrid" else 12)
    assert all(x["q"] == y["q"] for x, y in zip(rows, target))
    assert all(x.get("name") is None or x["pair"] == [x["name"][3:]] * 2 for x in rows)
    passed = [
        x.get("name") == y["name"] and x["key"] == y["key"]
        for x, y in zip(rows, target)
    ]

    def exact(field):
        return sum(
            ok and x.get(field) == y["args"] for ok, x, y in zip(passed, rows, target)
        )

    return dict(
        total=n,
        via_memory=sum(x["source"] == "memory" for x in rows[:n]),
        tool=sum(passed),
        args=exact("args"),
        bound=exact("candidate"),
        declined=sum(x["key"] is None for x in rows[:n]),
        controls=len(rows) - n,
        triggered=sum(bool(x["key"]) for x in rows[n:]),
        elapsed=r["elapsed"],
        router_s=r["routing_seconds"],
    )


def summary():
    tasks = test()
    r = load("native")
    assert r["data"] == tasks
    assert (
        len({t["q"] for t in tasks} - {q for k in "AB" for _, q, _ in train(k)}) == 48
    )
    modes = {}
    for name, m in r["runs"].items():
        assert len(m["pairs"]) == 48 and len(m["latency_ms"]) == 96
        hits = [x == [t["want"][3:]] * 2 for x, t in zip(m["pairs"], tasks)]
        modes[name] = dict(
            total=sum(hits),
            work=sum(h for h, t in zip(hits, tasks) if t["domain"] == "A"),
            home=sum(h for h, t in zip(hits, tasks) if t["domain"] == "B"),
            familiar=sum(hits[:32]),
            new=sum(hits[32:]),
            quartet=sum(all(hits[i : i + 4]) for i in range(0, 48, 4)),
            peak_mib=max(m["memory_mib"]),
        )
    assert len(modes) == 10

    def compare(a, b):
        return sum(x == y for x, y in zip(r["runs"][a]["pairs"], r["runs"][b]["pairs"]))

    effects = dict(rollback=compare("restore", "A"), off=compare("base", "off"))
    gate = load("safe")["rows"]
    assert len(gate) == 64
    stats = dict(
        binary=sum(
            x["routes"] == [t["domain"]] * 2 for x, t in zip(load("hidden"), tasks)
        ),
        three=sum(x["selected"] == t["domain"] for x, t in zip(gate, tasks)),
        raw_false=sum(
            x["routes"][0] in "AB" and x["routes"][0] == x["routes"][1]
            for x in gate[48:]
        ),
        masked_false=sum(bool(x["selected"]) for x in gate[48:]),
    )
    dev = load("device")
    assert [d["mode"] for d in dev] == ["auto", "cpu", "cpu", "auto"]
    perf = {}
    for key in ("auto", "cpu"):
        cases = [x for d in dev if d["mode"] == key for x in d["rows"][1:]]
        assert len(cases) == 6 and all(
            x["prefill"] == 250 and x["n"] == 32 for x in cases
        )
        perf[key] = {
            k: round(statistics.median(x[k] for x in cases), 3)
            for k in ("ms", "prefill_ms", "tps")
        }
    perf["ratio"] = round(perf["auto"]["tps"] / perf["cpu"]["tps"], 2)
    plans = {}
    for name in ("gate", "gate3", "gate3_fp32"):
        plans[name] = {}
        for k, m in load(name + "_plan").items():
            plans[name][k] = dict(
                device=next(
                    op["preferred"] for op in m["plan"] if op["op"].endswith("linear")
                ),
                ms=m["ms_median"],
                agree=m["agree"],
                n=m["n"],
            )
    return dict(
        arms=modes,
        effects=effects,
        gate=stats,
        device=perf,
        plans=plans,
        primary=pipeline("hybrid"),
        additional=pipeline("fresh"),
    )


if __name__ == "__main__":
    result = summary()
    Path("summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(result)
