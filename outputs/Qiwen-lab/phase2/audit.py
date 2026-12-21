"""Recompute all reported scores locally, from raw outputs without an inference service."""

import hashlib
import json
import math
import statistics
from pathlib import Path

med = statistics.median


def read(p):
    return json.loads(Path(p).read_text())


def rl(x, n=2):
    return round(x, n)


def p95(a):
    return sorted(a)[math.ceil(0.95 * len(a)) - 1]


def capacity(folder, size, kind):
    group = [read(f"{folder}/{size}-{kind}-{i}.json") for i in range(3)]
    events = [e for r in group for e in r["events"]]
    fg = [e for e in events if e["role"] == "fg"]
    bg = [e for e in events if e["role"] == "bg"]
    lost = [e for e in events if e["role"] == "cut"]
    assert (
        len(fg) == len(bg) == (90 if folder == "long" else 45)
        and len(lost) * 3 == len(fg) * 2
    )
    assert all(e["interrupted"] and e["tokens"] == 4 for e in lost)
    assert all(not e["interrupted"] for e in fg + bg)
    assert all(r["rep"] == i and r["label"] == kind for i, r in enumerate(group))
    peaks = [r["peak"] for r in group]
    return {
        "size": size,
        "kind": kind,
        "peaks": peaks,
        "peak_mib": med(peaks),
        "max_mib": max(peaks),
        "fg_p95_ms": rl(p95([e["first_ms"] for e in fg])),
        "fg_median_ms": rl(med(e["first_ms"] for e in fg)),
        "bg_first_ms": rl(med(e["first_ms"] for e in bg)),
        "tps": med(r["summary"]["bg_tps"] for r in group),
        "seconds": rl(med(r["seconds"] for r in group)),
        "fg_hits": sum(e["ok"] for e in fg),
        "bg_hits": sum(e["ok"] for e in bg),
        "n": len(fg),
        "lost": sum(e["tokens"] for e in lost),
        "swap_delta": [r["swap_end"] - r["swap_before"] for r in group],
    }


def transfer(d):
    pairs = d["cases"]
    assert len(pairs) == len({row[1] for row in pairs}) == 200
    stats = {}
    for key, r in d["runs"].items():
        letters = r["letters"]
        answers = r["answers"]
        assert len(answers) == len(pairs)
        scores = []
        for (group, _, y), pred in zip(pairs, answers):
            if r["mode"] == "second" and group == "dated":
                y = 0
            scores.append(pred == [letters[y], letters[1 - y]])
        assert scores == r["paired"]
        a = r.get("arithmetic", [])
        stats[key] = {
            g: sum(h for row, h in zip(pairs, scores) if row[0] == g)
            for g in sorted({x[0] for x in pairs})
        }
        stats[key].update(
            controls=sum(scores[1::2]),
            total=sum(scores),
            prompt=rl(r["mean_prompt"], 1),
            arithmetic=sum(
                str((i // 10 + (-1 if d.get("replay") else 1) * (i % 10)) % 10) == x
                for i, x in enumerate(a)
            )
            if a
            else None,
        )
    return stats


def main():
    out = {}
    for folder in ["long", "runs"]:
        out[folder] = []
        for size in ["4", "9"]:
            for kind in (
                ["default", "small"]
                if folder == "long"
                else ["default", "cp1", "mid", "small", "cold"]
            ):
                if len(list(Path(folder).glob(f"{size}-{kind}-*.json"))) == 3:
                    o = capacity(folder, size, kind)
                    print(
                        folder,
                        size,
                        kind,
                        o["peak_mib"],
                        o["max_mib"],
                        o["fg_p95_ms"],
                        o["tps"],
                        o["seconds"],
                        o["fg_hits"],
                        o["bg_hits"],
                    )
                    out[folder].append(o)
    out["budget_check"] = {}
    for size in ["4", "9"]:
        compare = {r["kind"]: r for r in out["long"] if r["size"] == size}
        if not {"default", "small"}.issubset(compare):
            continue
        a, b = compare["default"], compare["small"]
        hits = lambda r: (r["fg_hits"] + r["bg_hits"]) / (r["n"] * 2)
        out["budget_check"][size] = {
            "default_exceeds_every_run": min(a["peaks"]) > 8192,
            "limited_stays_under": b["max_mib"] <= 8192,
            "saving_mib": rl(a["max_mib"] - b["max_mib"]),
            "p95_ratio": rl(b["fg_p95_ms"] / a["fg_p95_ms"], 4),
            "tps_ratio": rl(b["tps"] / a["tps"], 4),
            "accuracy_difference_pp": rl((hits(b) - hits(a)) * 100),
            "swap_unchanged": all(v == 0 for r in (a, b) for v in r["swap_delta"]),
            "throughput_and_latency_ok": b["tps"] >= 0.85 * a["tps"]
            and b["fg_p95_ms"] <= 1.20 * a["fg_p95_ms"],
            "accuracy_ok": hits(b) >= hits(a) - 0.02,
            "elapsed_ratio": rl(b["seconds"] / a["seconds"], 4),
        }
    for dataset in ["transfer", "fresh"]:
        if not Path(dataset + ".json").exists():
            continue
        t = read(dataset + ".json")
        out[dataset] = transfer(t)
        print(dataset)
        for k, x in out[dataset].items():
            print(k, x["dated"], x["controls"], x["total"], x["arithmetic"])
        for k in ("original", "reversed"):
            m = t["models"][k]
            assert (
                hashlib.sha256(Path(m["file"]).read_bytes()).hexdigest() == m["sha256"]
            )
        for a, b in [("personal", "restart"), ("base", "rollback")]:
            if b in t["runs"]:
                out[dataset + "_" + b + "_diff"] = sum(
                    u != v
                    for key in ["answers", "arithmetic"]
                    for u, v in zip(t["runs"][a][key], t["runs"][b][key])
                )
                print(b, out[dataset + "_" + b + "_diff"])
    if Path("tools.json").exists():
        raw = read("tools.json")
        if Path("native-test.json").exists():
            direct = read("native-test.json")
            assert direct["tasks"] == raw["tasks"]
            if "off" in direct["results"]:
                out["native_rollback_diff"] = sum(
                    a != b
                    for pair_a, pair_b in zip(
                        raw["results"]["base"], direct["results"]["off"]
                    )
                    for a, b in zip(pair_a, pair_b)
                )
                out["native_math_changed"] = sum(
                    a != b
                    for a, b in zip(direct["math"]["direct"], direct["math"]["off"])
                )
            raw["results"].update(direct["results"])
            out["native_arithmetic"] = {
                k: sum(x == str((i // 10 - i % 10) % 10) for i, x in enumerate(v))
                for k, v in direct["math"].items()
            }
            for m in read("native-train.json")["models"].values():
                assert (
                    hashlib.sha256(Path(m["file"]).read_bytes()).hexdigest()
                    == m["sha256"]
                )
            print("native control", out["native_arithmetic"])
        out["tools"] = {}

        def normal(row, r):
            _g, _q, _gold, a, d, t = row
            args = r["args"]
            return (
                r["hit"]
                and isinstance(args, dict)
                and args.get("time")
                in (t, {"上午十点": "10:00", "下午四点": "16:00"}.get(t, t))
                and {**args, "time": t} == {"action": a, "day": d, "time": t}
            )

        for tag, results in raw["results"].items():
            items = list(zip(raw["tasks"], results))
            assert len(results) == 50
            for (g, q, gold, a, d, t), pair in items:
                if tag == "inverse" and g == "dated":
                    gold = "add_event"
                assert len(pair) == 2
                for r in pair:
                    if gold:
                        assert r["hit"] == (
                            r["name"] == gold and r["finish"] != "length"
                        )
                        assert r["exact"] == (
                            r["hit"] and r["args"] == {"action": a, "day": d, "time": t}
                        )
            need = [(q, pair) for q, pair in items if q[0] != "none"]

            def count(test, rows=need):
                return sum(all(test(q, r) for r in pair) for q, pair in rows)

            score = {
                "choose": count(lambda q, r: r["hit"]),
                "strict": count(lambda q, r: r["exact"]),
                "normal": count(normal),
                "none": sum(
                    all(r["hit"] for r in pair) for q, pair in items if q[0] == "none"
                ),
            }
            score.update(
                {
                    g: sum(all(r["hit"] for r in pair) for q, pair in need if q[0] == g)
                    for g in ["dated", "timed", "explicit"]
                }
            )
            assert len(items) == 50 and len(need) == 40
            out["tools"][tag] = score
            print(tag, score)
    if Path("soak.json").exists():
        s = read("soak.json")
        out["soak"] = {
            "seconds": s[-1]["seconds"],
            "replays": sum("summary" in row for row in s),
            "last": s[-1]["mib"],
            "max": max(max(row.get("end", 0), row["mib"]) for row in s),
            "swap_change": s[-1]["swap"] - s[0]["swap"],
        }
        print("soak", out["soak"])
    Path("summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
