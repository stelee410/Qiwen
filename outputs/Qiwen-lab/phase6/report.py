"""Aggregate decode using total time, separate the repeated question."""

import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(Path(path).read_text())


def agg(runs):
    count = sum(r["decode_tokens"] for r in runs)
    dt = sum(r["decode_s"] for r in runs)
    latency = sorted(d for r in runs for d in r["latency_ms"])

    def total(k):
        return sum(r["decode"].get(k, 0) for r in runs)

    paged = total("unique_requests") > 0
    return {
        "decode_tokens": count,
        "decode_tps": count / dt,
        "p50_ms": median(latency),
        "p95_ms": latency[int(0.95 * len(latency))],
        "ttft_s": [r["ttft_s"] for r in runs],
        "hit_rate": 1 - total("misses") / total("unique_requests") if paged else None,
        "io_wait_fraction": total("io_wait_s") / dt,
        "requested_mib_per_token": total("requested_bytes") / count / 2**20,
        "disk_mib_per_token": total("disk_read") / count / 2**20,
    }


def compare(path, baseline):
    data = read(path)
    got = data["runs"]
    checks = []
    for r, b in zip(got, baseline, strict=True):
        assert (
            r["question"] == b["question"] and r["prompt_tokens"] == b["prompt_tokens"]
        )
        checks.append(r["ids"] == b["ids"])
    return {
        "file": path,
        "peak_gib": data["peak_gib"],
        "within_target": data["within_target"],
        "slots": data["slots"],
        "expert_gib": data["pool_bytes"] / 2**30,
        "matching_ids": checks,
        "distinct": agg(got[:2]),
        "repeat": agg(got[2:]),
    }


if __name__ == "__main__":
    base = read("resident.json")["runs"]
    results = [
        compare(path, base)
        for path in (
            "resident.json",
            "sync.json",
            "paged8.json",
            "paged12.json",
            "paged16.json",
        )
    ]
    output = json.dumps(results, indent=2) + "\n"
    print(output)
    Path("summary.json").write_text(output)
    if any(not all(r["matching_ids"]) or r["within_target"] is False for r in results):
        raise SystemExit("check token parity / budget")
