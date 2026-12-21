"""Recompute every metric from recorded IDs, counters and per-step wall times."""

from pathlib import Path
from pairs import compare
import csv, json, sys, math
import numpy as np
from score import load, check, swap, sha, check_io
from audit32 import learn, timing as previous_timing, guard
from tasks33 import tasks
from engine import load_tokenizer, MODEL, REV

ORDER = """ref resident long
old1 old long
live1 reward long
live2 reward long
old2 old long
regression reward regress""".splitlines()


def metrics(runs):
    z = previous_timing(runs)
    if not z["requested"] and not z["misses"]:
        z["disk_ratio"] = 0.0
    blocks = z["blocks"]
    windows = [
        (64 / sum(t[i : i + 64]), r["name"], i + 1)
        for r in runs
        for t in [r["latency"]]
        for i in range(len(t) - 63)
    ]
    value, name, index = min(windows)
    z.update(
        above=sum(x >= 40 for x in blocks),
        rolling_min=value,
        rolling_n=len(windows),
        rolling_above=sum(x >= 40 for x, _, _ in windows),
        worst_task=name,
        worst_start=index,
        ready=sum(r["decode"].get("ready", 0) for r in runs),
    )
    return z


def inspect_policy(cur, prev, decode, allocation, mode):
    def diff(k):
        return cur[k] - prev.get(k, 0)

    t = np.array(cur["policy_layers"])
    check(t.shape == (40, 33) and np.isfinite(t).all(), "policy trace")
    counts = t[:, 0]
    check(
        counts.tolist() == cur["capacities"]
        and min(counts) >= 64
        and max(counts) <= 256
        and sum(counts) == 3440,
        "cache bounds",
    )
    check(
        np.all(counts == np.array(allocation) + t[:, 9] - t[:, 10])
        and np.max(abs(counts - np.array(allocation))) <= 16,
        "slot ownership",
    )
    check(
        cur["moves"]
        == t[:, 9].sum()
        == t[:, 10].sum()
        == cur["received"]
        == cur["donated"],
        "slot conservation",
    )
    check(
        t[:, 5].sum() == cur["decisions"] == cur["reads"] == t[:, 23:].sum(),
        "value training samples",
    )
    check(
        diff("decisions") == decode["issued"]
        and abs(diff("joined_ns") - decode["join_ns"]) < 1,
        "io feedback",
    )
    check(
        cur["hits"] <= cur["decisions"]
        and cur["promoted"] == sum(t[:, 7])
        and cur["skipped"] == sum(t[:, 8]),
        "selection counts",
    )
    if mode == "reward":
        total = int(cur["steps"] / 39)
        check(
            [i for i, n in cur["events"]] == list(range(64, total, 64)),
            "balance cadence",
        )
        check(
            all(0 <= n <= 8 and n % 2 == 0 for _, n in cur["events"])
            and sum(n for _, n in cur["events"]) == cur["moves"],
            "move history",
        )
    else:
        check(cur["moves"] == 0 and counts.tolist() == allocation, "fixed memory")
        if mode == "locked":
            check(cur["promoted"] == cur["skipped"] == 0, "fixed threshold")
    return dict(
        moves=diff("moves"),
        promoted=diff("promoted"),
        skipped=diff("skipped"),
        probes=diff("probes"),
        ghost_hits=diff("ghosts"),
        estimated_avoided_ms=diff("avoided_ns") / 1e6,
        penalty_ms=diff("penalty_ns") / 1e6,
        join_ms=diff("joined_ns") / 1e6,
        modelled_value_ms=(diff("avoided_ns") - diff("penalty_ns") - diff("joined_ns"))
        / 1e6,
        capacities=cur["capacities"],
    )


def verify(d, ref, items, tok, allocation):
    total = match = 0
    rows = []
    prev = {}
    for r, q, (name, prompt, n, ans) in zip(d["runs"], ref, items, strict=True):
        for z in (q, r):
            check(
                (z["name"], z["prompt"], z["expected"]) == (name, prompt, ans),
                "task " + name,
            )
            check(
                len(z["ids"]) == len(q["ids"]) <= n
                and tok.decode(z["ids"]) == z["text"],
                "decode",
            )
        if d["suite"] == "long":
            check(len(r["ids"]) == n, "short")
        times = r["latency"]
        check(
            len(times) == len(r["ids"]) - 1
            and all(math.isfinite(x) and x > 0 for x in [r["ttft"], *times]),
            "timing",
        )
        total += len(q["ids"])
        match += sum(a == b for a, b in zip(q["ids"], r["ids"], strict=True))
        policy = {}
        if d["mode"] != "resident":
            dec = r["decode"]
            check(
                dec["unique_requests"] == 320 * len(times)
                and dec["layer_calls"] == 40 * len(times),
                "routes",
            )
            check_io(r["prefill"], False)
            check_io(dec, True)
            learn(r, prev, "online")
            if d["mode"] != "old":
                policy = inspect_policy(r["learning"], prev, dec, allocation, d["mode"])
            prev = r["learning"]
        if times:
            rows.append(dict(name=name, **metrics([r]), **policy))
    peak = max(d["final"][k] for k in ("peak_rss", "peak_physical", "mlx_peak")) / 2**30
    check(peak == d["peak"], "peak")
    ok = swap(d["swap1"]) <= swap(d["swap0"])
    ratio = min(t["disk_ratio"] for t in rows)
    return dict(
        tasks=rows,
        match=match,
        total=total,
        peak=peak,
        swap_ok=ok,
        min_disk=ratio,
        valid=match == total
        if d["mode"] == "resident"
        else guard(peak, ok, match, total, ratio),
    )


def historical():
    prefix = Path("../v032/run01")
    return (
        load(prefix / "ref.json")["runs"]
        + load(prefix / "freshref.json")["runs"]
        + load("../v031/run01/resident.json")["runs"]
        + load("../v031/run01/extra_ref.json")["runs"]
        + load("../v030bench/run01/resident.json")["runs"][:1]
    )


def score(out):
    tok = load_tokenizer(MODEL)
    check((out / "order.txt").read_text().splitlines() == ORDER, "arm order")
    check(
        load("../phase6/weights.json")["pack_sha256"]
        in (out / "weights.log").read_text(),
        "weights",
    )
    check(sha("arc100.json") == sha("../v030bench/arc100.json"), "arc")
    base = load(out / "ref.json")
    check(
        base["revision"] == REV and base["chunk"] == 8 and "gpu" in base["backend"],
        "model",
    )
    for k in ("allocation", "calibration"):
        check(
            sha(out / (k + ".json"))
            == sha("../v032/run01/" + k + ".json")
            == base["policy" if k == "calibration" else k],
            k,
        )
    allocation = load(out / "allocation.json")["8"]["counts"]
    raw = {}
    rows = {}
    for line in ORDER:
        key, mode, suite = line.split()
        d = raw[key] = load(out / (key + ".json"))
        check((d["mode"], d["suite"]) == (mode, suite), "arm")
        for k in [
            "revision",
            "backend",
            "device",
            "os",
            "versions",
            "chunk",
            "allocation",
            "policy",
        ]:
            check(d[k] == base[k], k)
        for k, h in d["source"].items():
            check(sha(k) == h, k)
        if mode != "resident":
            check(
                d["library"]
                == (out / ("old.sha256" if mode == "old" else "reward.sha256"))
                .read_text()
                .strip(),
                "binary record",
            )
        rows[key] = verify(
            d,
            historical() if suite == "regress" else base["runs"],
            list(tasks(tok, suite)),
            tok,
            allocation,
        )
    check(
        [r["learning"]["sha"] for r in raw["old1"]["runs"]]
        == [r["learning"]["sha"] for r in raw["old2"]["runs"]],
        "baseline drift",
    )
    groups = {
        k: [metrics([raw[k + str(i)]["runs"][j] for i in (1, 2)]) for j in (0, 1)]
        for k in ("old", "live")
    }
    live = [r for k in ("live1", "live2") for r in rows[k]["tasks"]]
    current = [rows[k] for k in ("live1", "live2", "regression")]
    valid = all(t["valid"] for t in rows.values())
    arc = [r for r in raw["regression"]["runs"] if r["expected"]]
    result = dict(
        rows=rows,
        paired=compare(raw),
        groups=groups,
        valid=valid,
        whole=valid and min(t["tps"] for t in live) >= 40,
        stable=valid and all(t["rolling_min"] >= 40 and t["tps"] >= 40 for t in live),
        match=sum(x["match"] for x in current),
        total=sum(x["total"] for x in current),
        peak=max(x["peak"] for x in current),
        arc=[sum(t["text"].strip() == t["expected"] for t in arc), len(arc)],
        initial=allocation,
        device=base["device"],
        versions=base["versions"],
    )
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        cols = "name steps tps ttft_s p95_ms above windows rolling_min rolling_above rolling_n wait_ms read_mib disk_ratio misses requested hits waste promoted skipped moves join_ms modelled_value_ms".split()
        w.writerow(["arm", "peak_gib", *cols])
        for k, row in rows.items():
            for t in row["tasks"]:
                w.writerow([k, row["peak"], *[t.get(c, "") for c in cols]])
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    for k, group in groups.items():
        print(k, [round(r["tps"], 3) for r in group])
    print(
        {
            k: v
            for k, v in result.items()
            if k not in ("rows", "groups", "initial", "device", "versions", "paired")
        }
    )
    return result


if __name__ == "__main__":
    score(Path(sys.argv[1]))
