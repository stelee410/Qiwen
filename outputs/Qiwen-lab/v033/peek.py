import sys, json
from pathlib import Path

for file in sys.argv[1:]:
    path = Path(file)
    d = json.loads(path.read_text())
    ref = json.loads((path.parent / "ref.json").read_text())["runs"]
    print(path, d["peak"])
    p = {}
    for r, b in zip(d["runs"], ref):
        z = r["decode"]
        ts = r["latency"]
        n = len(ts)
        a = r["learning"]
        blocks = [64 / sum(ts[i : i + 64]) for i in range(n - 63)]
        print(
            r["name"],
            "equal",
            r["ids"] == b["ids"],
            "tps",
            round(n / sum(ts), 3),
            "min",
            round(min(blocks), 2),
            "above",
            sum(t >= 40 for t in blocks),
            len(blocks),
            "wait",
            round(z["io_wait_s"] * 1000 / n, 2),
            "mib",
            round(z["requested_bytes"] / 2**20 / n, 2),
            "miss",
            z["misses"],
            "hit",
            z["useful"],
            "waste",
            z["issued"] - z["useful"],
            "disk",
            z["disk_read"] / z["requested_bytes"],
        )
        print(
            {
                k: round(a[k] - p.get(k, 0))
                for k in (
                    "moves",
                    "promoted",
                    "skipped",
                    "probes",
                    "decisions",
                    "joined_ns",
                    "avoided_ns",
                    "penalty_ns",
                    "ghosts",
                )
                if k in a
            }
        )
        print(a.get("capacities", ""))
        p = a
