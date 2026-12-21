"""Verify real outputs and prequential learning independently of printed speeds."""

from pathlib import Path
import sys, json, csv, math
import numpy as np
from score import check, swap, load, sha, check_io
from prepare import STRIDE
from adaptive import FIELDS

ORDER = """ref resident trial
old1 old trial
fixed1 frozen trial
live1 online trial
live2 online trial
fixed2 frozen trial
old2 old trial
regression online regress""".splitlines()
ARM = ["old", "fixed", "live"]


def timing(runs):
    delays = [v for r in runs for v in r["latency"]]
    blocks = [
        64 / sum(ts[j : j + 64])
        for r in runs
        for ts in [r["latency"]]
        for j in range(0, len(ts) - 63, 64)
    ]

    def c(k):
        return sum(r["decode"].get(k, 0) for r in runs)

    n = len(delays)
    read = c("requested_bytes")
    return dict(
        steps=n,
        tps=n / sum(delays),
        p95_ms=float(np.percentile(delays, 95)) * 1e3,
        ttft_s=float(np.mean([r["ttft"] for r in runs])),
        windows=len(blocks),
        above=sum(t >= 25 for t in blocks),
        slowest=min(blocks),
        blocks=blocks,
        wait_ms=c("io_wait_s") * 1e3 / n,
        read_mib=read / 2**20 / n,
        disk_ratio=c("disk_read") / max(1, read),
        misses=c("misses"),
        requested=c("issued"),
        hits=c("useful"),
        waste=c("issued") - c("useful"),
        precision=c("useful") / max(1, c("issued")),
        coverage=c("useful") / max(1, c("misses")),
    )


def guard(peak, swap_ok, match, total, ratio):
    return peak <= 8 and swap_ok and match == total and ratio >= 0.95


def learn(r, previous, mode):
    cur = r["learning"]
    table = np.array(cur["per_layer"])
    check(
        table.shape == (40, 10)
        and np.allclose(table.sum(0), [cur[k] for k in FIELDS], rtol=0, atol=1e-7),
        "state sums",
    )
    a = {k: cur[k] - previous.get(k, 0) for k in FIELDS}
    check(a["steps"] == 39 * len(r["latency"]), "layer samples")
    check(
        a["reads"] == r["decode"]["issued"] and a["hits"] == r["decode"]["useful"],
        "physical reads vs predictions",
    )
    check(
        0 <= a["hits0"] <= a["reads0"] <= a["examples"]
        and 0 <= a["loss"] <= a["examples"]
        and 0 <= a["loss0"] <= a["examples"],
        "loss",
    )
    if mode == "frozen":
        check(
            cur["weight_norm"] == 0
            and a["loss"] == a["loss0"]
            and a["changed"] == a["updates"] == 0,
            "frozen changed",
        )
    else:
        check(a["updates"] == a["examples"], "labels")
        if a["steps"]:
            check(
                cur["sha"] != previous.get("sha") and cur["weight_norm"] > 0,
                "no update",
            )
        else:
            check(cur["sha"] == previous["sha"], "prefill trained")
    return a


def analysis(a):
    return dict(
        samples=int(a["examples"]),
        loss=a["loss"] / a["examples"],
        loss0=a["loss0"] / a["examples"],
        reads=int(a["reads"]),
        reads0=int(a["reads0"]),
        hits=int(a["hits"]),
        hits0=int(a["hits0"]),
        waste=int(a["reads"] - a["hits"]),
        waste0=int(a["reads0"] - a["hits0"]),
        changed=int(a["changed"]),
        net=int(2 * a["hits"] - a["reads"]),
        net0=int(2 * a["hits0"] - a["reads0"]),
    )


def verify(d, reference, items, tok):
    total = match = 0
    prev = {}
    rows = []
    for r, q, item in zip(d["runs"], reference, items, strict=True):
        name, prompt, n, ans = item
        for z in (q, r):
            check(
                (z["name"], z["prompt"], z["expected"]) == (name, prompt, ans),
                "prompt drift",
            )
            check(tok.decode(z["ids"]) == z["text"], "decode")
        check(len(r["ids"]) == len(q["ids"]) <= n, "length")
        check(
            len(r["latency"]) == len(r["ids"]) - 1
            and all(v > 0 and math.isfinite(v) for v in [r["ttft"], *r["latency"]]),
            "time",
        )
        total += len(q["ids"])
        match += sum(x == y for x, y in zip(q["ids"], r["ids"], strict=True))
        if d["mode"] != "resident":
            check(r["decode"]["unique_requests"] == 320 * len(r["latency"]), "requests")
            check_io(r["decode"], True)
            check_io(r["prefill"], False)
        a = None
        if d["mode"] in ["online", "frozen"]:
            a = learn(r, prev, d["mode"])
            prev = r["learning"]
        if r["latency"]:
            rows.append(
                dict(name=name, **timing([r]), learning=analysis(a) if a else None)
            )
    peak = max(d["final"][k] for k in ["peak_physical", "peak_rss", "mlx_peak"]) / 2**30
    check(peak == d["peak"], "peak")
    ok = swap(d["swap1"]) <= swap(d["swap0"])
    ratio = min(r["disk_ratio"] for r in rows)
    return dict(
        peak=peak,
        swap_ok=ok,
        match=match,
        total=total,
        lowest_disk_ratio=ratio,
        valid=guard(peak, ok, match, total, ratio)
        if d["mode"] != "resident"
        else match == total,
        tasks=rows,
        learning=analysis(prev) if prev else None,
    )


def score(out):
    import bench32 as b

    tok = b.load_tokenizer(b.MODEL)
    check((out / "order.txt").read_text().splitlines() == ORDER, "order")
    check("100 / 100 match" in (out / "dataset.log").read_text(), "dataset")
    check(
        load("../phase6/weights.json")["pack_sha256"]
        in (out / "weights.log").read_text(),
        "weights",
    )
    raw = {line.split()[0]: load(out / (line.split()[0] + ".json")) for line in ORDER}
    base = raw["ref"]
    check(
        base["revision"] == b.REV and base["chunk"] == 8 and "gpu" in base["backend"],
        "model",
    )
    for name in ["allocation", "calibration"]:
        check(
            sha(out / (name + ".json")) == sha("../v031/run01/" + name + ".json"), name
        )
    check(
        base["allocation"] == sha(out / "allocation.json")
        and base["policy"] == sha(out / "calibration.json"),
        "policy",
    )
    check(sha("arc100.json") == sha("../v030bench/arc100.json"), "dataset")
    old = load("../phase6/sustained/resident.json")["runs"]
    check(
        all(x["ids"] == y["ids"] for x, y in zip(old, base["runs"][3:], strict=True)),
        "long reference drift",
    )
    prev = Path("../v031/run01")
    regression = (
        load(prev / "resident.json")["runs"]
        + load(prev / "extra_ref.json")["runs"]
        + load("../v030bench/run01/resident.json")["runs"][:1]
    )
    rows = {}
    for line in ORDER:
        key, mode, suite = line.split()
        d = raw[key]
        check((d["mode"], d["suite"]) == (mode, suite), "arm")
        for k in [
            "revision",
            "chunk",
            "backend",
            "versions",
            "os",
            "device",
            "allocation",
            "policy",
        ]:
            check(base[k] == d[k], k)
        for f, h in d["source"].items():
            check(sha(out / Path(f).name if f.endswith(".dylib") else f) == h, f)
        rows[key] = verify(
            d,
            regression if suite == "regress" else base["runs"],
            list(b.tasks(tok, suite)),
            tok,
        )
    for i in [1, 2]:
        a = raw[f"live{i}"]["runs"]
        f = raw[f"fixed{i}"]["runs"]
        for r, s in zip(a, f, strict=True):
            for ph in ["prefill", "decode"]:
                check(r[ph]["misses"] == s[ph]["misses"], "LRU mismatch")
            for k in ["steps", "examples", "reads0", "hits0", "loss0"]:
                check(r["learning"][k] == s["learning"][k], "shadow drift " + k)
    for k in ["live", "fixed"]:
        check(
            [r["learning"]["sha"] for r in raw[k + "1"]["runs"]]
            == [r["learning"]["sha"] for r in raw[k + "2"]["runs"]],
            "determinism",
        )
    groups = {}
    for arm in ARM:
        groups[arm] = {}
        for title, sl in [("new", slice(None, 3)), ("long", slice(3, None))]:
            byround = [raw[arm + str(i)]["runs"][sl] for i in [1, 2]]
            times = timing(byround[0] + byround[1])
            groups[arm][title] = dict(
                **times, rounds=[timing(q)["tps"] for q in byround]
            )
    arc = {
        k: sum(x["expected"] == x["text"].strip() for x in doc if x["expected"])
        for k, doc in [("resident", regression), ("online", raw["regression"]["runs"])]
    }
    valid = all(x["valid"] for x in rows.values())
    live = [x for i in ["live1", "live2"] for x in rows[i]["tasks"]]
    result = dict(
        rows=rows,
        groups=groups,
        hardware={
            k: base[k] for k in ["device", "versions", "os", "backend", "revision"]
        },
        arc=arc,
        valid=valid,
        all_tasks=valid and all(t["tps"] >= 25 for t in live),
        all_rounds=valid
        and all(min(t["rounds"]) >= 25 for t in groups["live"].values()),
        windows=sum(x["windows"] for x in live),
        above=sum(x["above"] for x in live),
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        cols = [
            "name",
            "steps",
            "tps",
            "ttft_s",
            "p95_ms",
            "read_mib",
            "wait_ms",
            "disk_ratio",
            "misses",
            "requested",
            "hits",
            "waste",
            "precision",
            "coverage",
            "above",
            "windows",
            "slowest",
        ]
        w.writerow(["arm", "peak_gib", *cols])
        for k, r in rows.items():
            for t in r["tasks"]:
                w.writerow([k, r["peak"], *[t[c] for c in cols]])
    for k, row in groups.items():
        print(k, [(a["rounds"], a["tps"]) for a in row.values()])
    print(
        "valid",
        valid,
        "all tasks",
        result["all_tasks"],
        "all rounds",
        result["all_rounds"],
    )
    return result


if __name__ == "__main__":
    score(Path(sys.argv[1]))
