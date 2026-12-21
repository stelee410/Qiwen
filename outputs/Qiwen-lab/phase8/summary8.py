"""All scores use two prompt orderings per item."""

import json
from pathlib import Path

import numpy as np


def summary():
    data = json.loads(Path("trials.json").read_text())
    trials = data["trials"]
    ref = [np.asarray(x["passed"]) for x in data["baseline"].values()]
    result = {
        "baseline": [int(x.sum()) for x in ref],
        "peak_gib": max(
            data["usage"][k] for k in ("peak_physical", "peak_rss", "mlx_peak")
        )
        / 2**30,
    }
    for mode in ("mistakes", "paired", "random"):
        group = [r for r in trials if r["mode"] == mode]
        scores = {}
        for method in ("final", "direct", "unfiltered"):
            old, new = [
                np.array([row[method][split]["passed"] for row in group])
                for split in data["baseline"]
            ]
            scores[method] = {
                "old": old.sum(1).tolist(),
                "new": new.sum(1).tolist(),
                "old_avg": float(old.sum(1).mean()),
                "new_avg": float(new.sum(1).mean()),
                "old_losses": float((~old & ref[0]).sum(1).mean()),
                "new_gained": float((new & ~ref[1]).sum(1).mean()),
            }
        scores["accepted"] = sum(r["version"] for r in group)
        scores["mistakes"] = [r["failed"] for r in group]
        result[mode] = scores
    trace = [t for row in trials for t in row["trace"]]
    preview = [p for t in trace for p in t["previews"]]
    wrong = [p for p in preview if not p["before"]]
    result.update(
        previews=len(preview),
        wrong=len(wrong),
        fixed=sum(p["after"] for p in wrong),
        preview_regressions=sum(p["before"] and not p["after"] for p in preview),
        median_preview_update_ms=float(np.median([p["ms"] for p in preview])),
        max_tick_ms=max(t["max_tick_ms"] for t in trace),
        accepted=sum(t["accepted"] for t in trace),
    )
    Path("summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    summary()
