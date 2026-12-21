"""Fit a static per-layer LRU pool from held-out calibration traffic."""

from pathlib import Path
import json, sys
import numpy as np
from pager import Slots
from prepare import LAYERS


def misses(rows, n):
    cache = Slots(n)
    return sum(len(cache.route(ids)[1]) for ids in rows)


def best(costs, total):
    # Exact multiple-choice knapsack for the specified grid, tie-break toward uniform.
    average = total // len(costs)
    cap = max(max(c) for c in costs)
    infinity = 10**15
    unit = len(costs) * cap**2 + 1
    dp = np.full(total + 1, infinity, dtype=np.int64)
    dp[0] = 0
    path = []
    for c in costs:
        curr = np.full_like(dp, infinity)
        picks = np.zeros_like(dp)
        for n, count in c.items():
            alt = dp[:-n] + count * unit + (n - average) ** 2
            mask = alt < curr[n:]
            picks[n:][mask] = n
            curr[n:][mask] = alt[mask]
        dp = curr
        path.append(picks)
    if dp[total] >= infinity:
        raise ValueError("unreachable capacity")
    result = []
    for layer in reversed(path):
        result.append(int(layer[total]))
        total -= result[-1]
    assert total == 0
    return result[::-1]


def main(out):
    data = json.loads((out / "routes.json").read_text())
    assert len(data["traces"]) == LAYERS
    grid = sorted(set(range(64, 201, 4)) | {86, 146})
    costs = [{n: misses(rows, n) for n in grid} for rows in data["traces"]]
    plans = {}
    for size, n in [(8, 86), (12, 146)]:
        v = best(costs, n * LAYERS)
        plans[str(size)] = {
            "counts": v,
            "baseline": sum(c[n] for c in costs),
            "optimized": sum(c[k] for c, k in zip(costs, v)),
        }
    (out / "allocation.json").write_text(json.dumps(plans, indent=2))
    print(plans)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
