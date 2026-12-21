"""Check new prompts, exploratory arms and regression independently."""

from pathlib import Path
import sys, csv, json
import bench32 as b
import transfer32
from audit32 import verify, timing, load, sha, check

PAIRS = {
    "pipefixed": ["pipefixed1", "pipefixed2"],
    "pipeline": ["overlap", "overlap2"],
    "fresh": ["fresh1", "fresh2"],
}
KEYS = [
    "overlap",
    "pipefixed1",
    "pipefixed2",
    "overlap2",
    "pipereg",
    "freshref",
    "fresh1",
    "fresh2",
]


def rolling(raw, keys):
    # Sensitivity analysis only. Overlapping windows are not independent trials.
    speeds = [
        (64 / sum(t[i : i + 64]), k, r["name"], i + 1)
        for k in keys
        for r in raw[k]["runs"]
        for t in [r["latency"]]
        for i in range(len(t) - 63)
    ]
    lowest, run, name, start = min(speeds)
    return dict(
        lowest=lowest,
        run=run,
        name=name,
        start=start,
        met=sum(x[0] >= 25 for x in speeds),
        count=len(speeds),
    )


def audit(out):
    tok = b.load_tokenizer(b.MODEL)
    raw = {k: load(out / (k + ".json")) for k in KEYS}
    records = {}
    baseline = load(out / "ref.json")
    for key, d in raw.items():
        fresh = key.startswith("fresh")
        reg = key == "pipereg"
        mode = (
            "resident"
            if key == "freshref"
            else "frozen"
            if "fixed" in key
            else "online"
        )
        suite = "holdout" if fresh else "regress" if reg else "trial"
        check((d["suite"], d["mode"]) == (suite, mode), "conditions")
        for k in (
            "device",
            "versions",
            "allocation",
            "policy",
            "revision",
            "chunk",
            "backend",
            "os",
        ):
            check(d[k] == baseline[k], k)
        check(
            mode == "resident" or "overlap.py" in d["source"], "missing implementation"
        )
        check(not fresh or "transfer32.py" in d["source"], "task generator")
        for f, h in d["source"].items():
            check(sha(out / Path(f).name if f.endswith(".dylib") else f) == h, f)
        ref = (
            raw["freshref"]
            if fresh
            else load(out / "regression.json")
            if reg
            else baseline
        )
        gen = transfer32.items if fresh else b.tasks
        rec = verify(d, ref["runs"], list(gen(tok, suite)), tok)
        if not fresh or key == "fresh2":
            control = (
                raw["fresh1"]
                if fresh
                else load(
                    out
                    / (
                        "regression.json"
                        if reg
                        else "fixed1.json"
                        if mode == "frozen"
                        else "live1.json"
                    )
                )
            )
            for r, c in zip(d["runs"], control["runs"], strict=True):
                check(
                    r["learning"] == c["learning"]
                    and r["decode"]["misses"] == c["decode"]["misses"],
                    "state drift " + key,
                )
        records[key] = rec
    groups = {}
    for arm, keys in PAIRS.items():
        groups[arm] = {}
        for title, sl in [("new", slice(None, 3)), ("long", slice(3, None))]:
            runs = [raw[k]["runs"][sl] for k in keys]
            groups[arm][title] = dict(
                **timing(runs[0] + runs[1]), rounds=[timing(x)["tps"] for x in runs]
            )
    valid = load(out / "summary.json")["valid"] and all(
        x["valid"] for x in records.values()
    )
    length = all(480 <= len(t["ids"]) <= 512 for t in raw["freshref"]["runs"][3:])
    result = {
        "valid": valid,
        "length": length,
        "groups": groups,
        "rows": records,
        "scores": {},
    }
    for arm, keys in PAIRS.items():
        ts = [t for k in keys for t in records[k]["tasks"]]
        marks = [t["tps"] for t in ts]
        r = dict(
            passed=valid
            and (arm != "fresh" or length)
            and min(marks) >= 25
            and all(min(g["rounds"]) >= 25 for g in groups[arm].values()),
            rolling=rolling(raw, keys),
            minimum=min(marks),
            met=sum(v >= 25 for v in marks),
            above=sum(t["above"] for t in ts),
            windows=sum(t["windows"] for t in ts),
            slowest=min(t["slowest"] for t in ts),
        )
        print(arm, [round(v["tps"], 3) for v in groups[arm].values()], r)
        result["scores"][arm] = r
    online = [
        records[k] for k in ["overlap", "overlap2", "pipereg", "fresh1", "fresh2"]
    ]
    result.update(
        peak=max(r["peak"] for r in online),
        match=sum(r["match"] for r in online),
        total=sum(r["total"] for r in online),
    )
    print("online peak/id", result["peak"], result["match"], result["total"])
    (out / "extra.json").write_text(json.dumps(result, indent=2))
    with (out / "extra.csv").open("w", newline="") as f:
        cols = "name steps tps p95_ms ttft_s wait_ms read_mib disk_ratio requested hits waste coverage above windows slowest".split()
        w = csv.writer(f)
        w.writerow(["arm", "peak_gib", *cols])
        for k, row in records.items():
            for t in row["tasks"]:
                w.writerow([k, row["peak"], *[t[c] for c in cols]])
    return result


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
