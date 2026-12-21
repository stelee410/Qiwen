"""Offline audit. Do not mix pilot, historical, transfer and scored runs."""

import json, sys, csv, math
from pathlib import Path
import numpy as np
import hashlib, re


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


from prepare import STRIDE

OLD = Path("../v030bench/run01")
ORDER = """resident resident full
extra_ref resident extra
old1 v030 perf
sync1 sync perf
gpu1 gpu full
gpu2 gpu perf
sync2 sync perf
old2 v030 perf
legacy gpu legacy
extra gpu extra
extra_sync sync extra""".splitlines()


def check_io(delta, spec):
    issued, used, ready = [delta.get(k, 0) for k in ("issued", "useful", "ready")]
    n = delta["misses"]
    check(
        0 <= ready <= used <= issued and used <= n <= delta["unique_requests"],
        "prefetch counts",
    )
    check(spec or not issued, "out-of-phase speculation")
    check(
        delta["requested_bytes"] == STRIDE * (n + issued - used),
        "speculation byte accounting",
    )


def validate(d, ref, items, tok):
    check(len(d["runs"]) == len(items), "run length")
    correct = total = 0
    for r, rr, item in zip(d["runs"], ref, items, strict=True):
        name, prompt, n, expected = item
        for row in [r, rr]:
            check(
                (row["name"], row["prompt"], len(row["ids"]), row["expected"])
                == (name, prompt, n, expected),
                "task mismatch",
            )
            check(tok.decode(row["ids"]) == row["text"], "decoded output")
        correct += sum(a == b for a, b in zip(r["ids"], rr["ids"], strict=True))
        total += n
        check(
            len(r["latency"]) == n - 1
            and all(math.isfinite(v) and v > 0 for v in [r["ttft"], *r["latency"]]),
            "timing",
        )
        if d["mode"] != "resident":
            check(r["decode"]["unique_requests"] == 320 * (n - 1), "router count")
            check_io(r["prefill"], False)
            check_io(r["decode"], d["mode"] == "gpu")
    peak = max(d["final"][k] for k in ["peak_physical", "peak_rss", "mlx_peak"]) / 2**30
    check(math.isclose(d["peak"], peak, abs_tol=1e-8), "peak")
    return dict(
        match=correct, total=total, swap_ok=swap(d["swap1"]) <= swap(d["swap0"])
    )


def metrics(docs):
    runs = [r for d in docs for r in d["runs"][:3]]
    times = [t for r in runs for t in r["latency"]]

    def count(k):
        return sum(r["decode"].get(k, 0) for r in runs)

    steps = len(times)
    misses, issued, used, ready, disk, req = [
        count(k)
        for k in ["misses", "issued", "useful", "ready", "disk_read", "requested_bytes"]
    ]
    return dict(
        steps=steps,
        peak=max(d["peak"] for d in docs),
        tps=steps / sum(times),
        p95=float(np.percentile(times, 95) * 1000),
        first_s=float(np.mean([d["runs"][0]["ttft"] for d in docs])),
        short_s=float(np.mean([r["ttft"] for d in docs for r in d["runs"][1:3]])),
        mean_ms=sum(times) * 1000 / steps,
        wait_ms=count("io_wait_s") * 1000 / steps,
        misses=misses,
        issued=issued,
        useful=used,
        ready=ready,
        wasted=issued - used,
        precision=used / max(1, issued),
        coverage=used / max(1, misses),
        on_time=ready / max(1, used),
        read_mib=req / steps / 2**20,
        disk_mib=disk / steps / 2**20,
        disk_ratio=disk / max(1, req),
    )


def acceptable(r):
    return (
        r["peak"] <= 8
        and r["match"] == r["total"]
        and r["swap_ok"]
        and r["disk_ratio"] >= 0.95
    )


def score(out):
    from driver import tasks, load_tokenizer, MODEL

    tok = load_tokenizer(MODEL)
    check((out / "order.txt").read_text().splitlines() == ORDER, "run schedule")
    raw = {line.split()[0]: load(out / (line.split()[0] + ".json")) for line in ORDER}
    ref = raw["resident"]
    check(
        ref["revision"] == load("../phase6/weights.json")["revision"]
        and ref["chunk"] == 8
        and "gpu" in ref["backend"],
        "checkpoint",
    )
    check(
        load("../phase6/weights.json")["pack_sha256"]
        in (out / "weights.log").read_text(),
        "pack verification",
    )
    check("100 / 100 match" in (out / "dataset.log").read_text(), "data verification")
    for f, h in ref["source"].items():
        check(h == sha(out / f if f.endswith(".dylib") else f), f)
    check(sha("arc100.json") == sha("../v030bench/arc100.json"), "dataset drift")
    check(
        ref["counts"] == load(OLD / "allocation.json")["8"]["counts"]
        and ref["policy"] == sha(out / "calibration.json"),
        "policy",
    )
    saved = load(OLD / "resident.json")["runs"]
    clean = load(OLD / "clean/resident.json")["runs"]
    ref_by_suite = dict(
        legacy=saved[:3],
        extra=raw["extra_ref"]["runs"],
        full=clean + saved[3:],
        perf=clean,
    )
    rows = {}
    for line in ORDER:
        label, mode, suite = line.split()
        d = raw[label]
        check((d["mode"], d["suite"]) == (mode, suite), label)
        for k in [
            "source",
            "policy",
            "backend",
            "chunk",
            "revision",
            "device",
            "versions",
            "counts",
            "os",
        ]:
            check(d[k] == ref[k], k)
        audit = validate(d, ref_by_suite[suite], list(tasks(tok, suite)), tok)
        rows[label] = dict(**metrics([d]), **audit)
    # The clean reference comes from v0.30. Also compare against the fresh resident.
    check(rows["resident"]["match"] == 404, "resident output changed")
    for label in [
        "gpu1",
        "gpu2",
        "sync1",
        "sync2",
        "old1",
        "old2",
        "extra",
        "extra_sync",
    ]:
        other = raw["extra_ref" if label.startswith("extra") else "resident"]
        check(
            all(
                r["ids"] == s["ids"] for r, s in zip(raw[label]["runs"], other["runs"])
            ),
            "output drift " + label,
        )
    for label, other in [("gpu1", "sync1"), ("gpu2", "sync2"), ("extra", "extra_sync")]:
        for x, y in zip(raw[label]["runs"][:3], raw[other]["runs"][:3], strict=True):
            for phase in ["prefill", "decode"]:
                check(x[phase]["misses"] == y[phase]["misses"], "LRU drift")
    groups = {k: metrics([raw[k + "1"], raw[k + "2"]]) for k in ["old", "sync", "gpu"]}
    arc = {
        k: sum(r["text"].strip() == r["expected"] for r in raw[k]["runs"][3:])
        for k in ["resident", "gpu1"]
    }
    valid = all(
        acceptable(r) for k, r in rows.items() if k not in ("resident", "extra_ref")
    )
    for k in ["gpu1", "gpu2", "legacy", "extra"]:
        check(rows[k]["issued"] > 0, "prefetch disabled")
    cal = load(out / "calibration.json")
    result = dict(
        hardware={
            k: ref[k] for k in ["device", "os", "backend", "versions", "revision"]
        },
        rows=rows,
        groups=groups,
        arc=arc,
        ane_layers=sum(c["preferred"] == "MLNeuralEngineComputeDevice" for c in cal),
        valid=valid,
        goal=valid and groups["gpu"]["tps"] >= 25,
        all_rounds=valid and min(rows[k]["tps"] for k in ["gpu1", "gpu2"]) >= 25,
        gain=groups["gpu"]["tps"] / groups["sync"]["tps"] - 1,
        gain_old=groups["gpu"]["tps"] / groups["old"]["tps"] - 1,
        extra_gain=rows["extra"]["tps"] / rows["extra_sync"]["tps"] - 1,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", *rows["gpu1"]])
        w.writeheader()
        for k, row in {**rows, **groups}.items():
            w.writerow(dict(label=k, **row))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("rows", "hardware")}, indent=2
        )
    )
    return result


if __name__ == "__main__":
    score(Path(sys.argv[1]))
