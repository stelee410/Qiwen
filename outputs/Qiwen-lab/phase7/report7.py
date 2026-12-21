"""Compute paired gains and regressions, averaged across five orders."""

import json
from pathlib import Path

import numpy as np

from native7 import TOKENS
from validate7 import summarize


def load_report(name):
    return json.loads(Path(name + ".json").read_text())


def main():
    report = load_report("school")
    rows = report["rows"]
    assert summarize(rows) == report["summary"]

    def hits(key):
        return np.array(
            [r["top"][key] == [TOKENS[int(r["want"] == "add_task")]] * 2 for r in rows]
        )

    base = hits("0")
    results = {}
    for mode in ("replay", "correct", "latest", "repeat", "refit", "joint", "wrong"):
        stats = []
        prev = np.tile(base, (5, 1))
        for n in range(1, 9) if mode in ("replay", "correct") else [8]:
            keys = [f"{seed}-{mode}-{n}" for seed in range(130, 135)]
            masks = np.array([hits(k) for k in keys])
            values = [report["summary"][k] for k in keys]
            taught = [
                len(
                    {
                        x
                        for lesson in report["feedback"][f"{s}-{mode}"][:n]
                        for x in lesson
                    }
                )
                for s in range(130, 135)
            ]
            stats.append(
                dict(
                    round=n,
                    unique_lessons=taught,
                    mean_taught=float(np.mean(taught)),
                    per_seed=masks.sum(1).tolist(),
                    accuracy=float(masks.mean()),
                    gains_vs_base=float((masks & ~base).sum(1).mean()),
                    losses_vs_base=float((~masks & base).sum(1).mean()),
                    losses_vs_previous=float((~masks & prev).sum(1).mean())
                    if mode in ("replay", "correct")
                    else None,
                    **{k: float(np.mean([r[k] for r in values])) for k in values[0]},
                )
            )
            prev = masks
        results[mode] = stats
        print(mode, [r["correct"] for r in stats], stats[-1])
    paged = load_report("paged")
    matched = load_report("matched")
    assert [r["top"] for r in paged["rows"]] == [r["top"] for r in matched["rows"]]
    assert [r["top"]["0"] for r in paged["rows"]] == [r["top"]["0"] for r in rows]
    out = {
        "baseline": report["summary"]["0"],
        "peak_gib": max(
            report["usage"][k] for k in ["mlx_peak", "peak_physical", "peak_rss"]
        )
        / 2**30,
        "results": results,
    }
    Path("summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
