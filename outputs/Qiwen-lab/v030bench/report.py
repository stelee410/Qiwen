"""Recompute a paired comparison from single-stream traces. Fail closed on protocol drift."""

import csv, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np

GiB = 2**30
STRIDE = 1769472
ARMS = {
    "resident": ("resident", 0),
    "uniform": ("uniform", 8),
    "layer": ("layer", 8),
    "native": ("native", 8),
    "native12": ("native", 12),
    "staged": ("native", 8),
    "wired": ("native", 8),
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def swap(s):
    m = re.search(r"used\s*=\s*([0-9.]+)([KMGT])", s)
    check(m, "unknown swap units")
    return float(m[1]) * 1024 ** ("KMGT".index(m[2]) + 1)


def gate(row, base):
    return (
        row["budget"] == 8
        and row["rounds"] == 2
        and row["valid"]
        and base["valid"]
        and row["tps"] >= 1.10 * base["tps"]
        and row["p95_ms"] <= 1.05 * base["p95_ms"]
    )


def validate(d, key, ref, repeat, alloc, items, native):
    mode, budget = ARMS[key]
    check(d["mode"] == mode and d["budget"] == budget and d["perf"] is repeat, key)
    for k in [
        "revision",
        "engine",
        "data",
        "chunk",
        "backend",
        "device",
        "versions",
        "os",
    ]:
        check(d[k] == ref[k], k)
    if mode == "native":
        check(d["native"] == native, "native hashes")
    if key == "wired":
        check(d["wired_limit"] == 8 * GiB and d["wrapper"] == sha("wired.py"), "wired")
    else:
        check("wired_limit" not in d, "unexpected wiring")
    n = {0: 0, 8: 86, 12: 146}[budget]
    counts = alloc[str(budget)]["counts"] if mode in ("layer", "native") else [n] * 40
    check(
        d["counts"] == counts and len(counts) == 40 and sum(counts) == 40 * n,
        "capacity",
    )
    if budget:
        check(min(counts) >= 64 and max(counts) <= 256, "slot counts")
    check(
        d["peak"]
        == max(d["final"][k] for k in ("peak_physical", "peak_rss", "mlx_peak")) / GiB,
        "peak",
    )
    check(len(d["runs"]) == (3 if repeat else 23), "questions")
    for i, r in enumerate(d["runs"]):
        ref_r = ref["runs"][i]
        for k in ("name", "prompt", "expected"):
            check(r[k] == ref_r[k], "input " + k)
        if i < 3:
            check(
                r["name"] == ("pp512", "code", "zh")[i]
                and len(r["prompt"]) == (512, 35, 36)[i]
                and len(r["ids"]) == 128,
                "length",
            )
        else:
            item = items[i - 3]["row"]
            check(
                r["name"] == item["id"]
                and r["expected"] == item["answerKey"]
                and len(r["ids"]) == 1,
                "ARC",
            )
        times = r["latency"]
        check(
            len(times) + 1 == len(r["ids"])
            and all(t > 0 and math.isfinite(t) for t in [r["ttft"], *times]),
            "timing",
        )
        if budget:
            check(r["decode"]["unique_requests"] == 320 * len(times), "requests")
            for phase in ["prefill", "decode"]:
                delta = r[phase]
                check(
                    0 <= delta["misses"] <= delta["unique_requests"]
                    and delta["requested_bytes"] == delta["misses"] * STRIDE,
                    "I/O",
                )
    return sum(
        a == b
        for r, s in zip(d["runs"], ref["runs"])
        for a, b in zip(r["ids"], s["ids"], strict=True)
    )


def metrics(key, docs, ref, exact):
    full = docs[0]
    perf = [r for d in docs for r in d["runs"][:3]]
    times = [t for r in perf for t in r["latency"]]

    def field(k):
        return sum(r["decode"].get(k, 0) for r in perf) / len(times)

    def tps(d):
        ts = [t for r in d["runs"][:3] for t in r["latency"]]
        return len(ts) / sum(ts)

    arc = full["runs"][3:]
    peak = max(d["peak"] for d in docs)
    no_growth = all(swap(d["swap1"]) <= swap(d["swap0"]) for d in docs)
    budget = full["budget"]
    tokens = [sum(len(r["ids"]) for r in d["runs"]) for d in docs]
    return dict(
        arm=key,
        budget=budget,
        rounds=len(docs),
        peak_gib=peak,
        tps=len(times) / sum(times),
        tps_full=tps(full),
        tps_repeat=tps(docs[1]) if len(docs) > 1 else None,
        p95_ms=float(np.percentile(times, 95) * 1000),
        steps=len(times),
        pp512_s=float(np.mean([d["runs"][0]["ttft"] for d in docs])),
        short_s=float(np.mean([r["ttft"] for r in perf if r["name"] != "pp512"])),
        arc_s=float(np.mean([r["ttft"] for r in arc])),
        arc_correct=sum(r["text"].strip() == r["expected"] for r in arc),
        read_mib=field("requested_bytes") / 2**20,
        disk_mib=field("disk_read") / 2**20,
        hit=1 - field("misses") / 320 if budget else None,
        wait_ms=field("io_wait_s") * 1000,
        prefill_gib=sum(r["prefill"].get("requested_bytes", 0) for r in full["runs"])
        / GiB,
        full_match=exact[0],
        match=sum(exact),
        total=sum(tokens),
        no_swap_growth=no_growth,
        valid=exact == tokens and no_growth and (not budget or peak <= budget),
    )


def report(out):
    ref = load(out / "resident.json")
    alloc = load(out / "allocation.json")
    inputs = load("arc100.json")["rows"]
    check(
        ref["data"]
        == sha("arc100.json")
        == "18c49fd189c54486efafc617bcff900a8157c213a0cc5c25cda45a21e1a12e48",
        "dataset",
    )
    check(
        ref["chunk"] == 8
        and ref["revision"] == load("../phase6/weights.json")["revision"]
        and ref["engine"] == sha("engine.py"),
        "model/engine",
    )
    check(
        load("../phase6/weights.json")["pack_sha256"]
        in (out / "weights.log").read_text(),
        "weights",
    )
    check("100 / 100 match" in (out / "dataset.log").read_text(), "data log")
    (staging,) = out.glob("staging.*")
    for f in ["stage.h", "native.py", "pager.c", "engine.py"]:
        check(sha(staging / f) == sha(f), f)
    rows = {}
    for key, (mode, budget) in ARMS.items():
        dll = (staging if key == "staged" else out) / "pager.dylib"
        hashes = [sha("native.py"), sha("pager.c"), sha(dll)]
        docs = [load(out / (key + ".json"))]
        if budget:
            docs.append(
                load(out / (key + ("r" if key == "native12" else "2") + ".json"))
            )
        exact = [
            validate(d, key, ref, i == 1, alloc, inputs, hashes)
            for i, d in enumerate(docs)
        ]
        rows[key] = metrics(key, docs, ref, exact)
    for k, row in rows.items():
        row["gain"] = (
            row["tps"] / rows["uniform"]["tps"] - 1 if row["budget"] == 8 else None
        )
        row["pass"] = (
            gate(row, rows["uniform"])
            if row["budget"] == 8 and k != "uniform"
            else None
        )
    result = dict(
        hardware={
            k: ref[k] for k in ["device", "os", "backend", "versions", "revision"]
        },
        arms=rows,
        core=load(out / "core.json"),
        shared=load(out / "shared.json"),
        order=(out / "order.txt").read_text().split(),
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows["uniform"]))
        w.writeheader()
        w.writerows(rows.values())
    for row in rows.values():
        print(
            row["arm"],
            " ".join(f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)),
            row["valid"],
            row["pass"],
        )
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    report(folder)
