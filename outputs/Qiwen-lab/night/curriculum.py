"""Paired fresh-panel check, never uses these labels for training or selection."""

import sys
from pathlib import Path

import numpy as np
from plastic22 import ZERO, Brain, metrics

from common_night import check, get, save, sha, stamp


def measure(seed):
    check()
    tag = sha("fresh.json")
    assert tag == get("protection.json")["sha"]
    trials = {}
    snapshots = {}
    for k in ("active", "randomorder", "coverage"):
        p = Path(f"{k}-{seed}-00.json")
        stats = get(p)
        assert stats["sha"] == sha(p.with_suffix(".npz"))
        snapshots[k] = stats["sha"]
        assert len(stats["steps"]) == 400 and stats["seed"] == seed
        with np.load(p.with_suffix(".npz")) as z:
            trials[k] = z["keep"]
    selected = {"base": ZERO, **trials}
    out = {}
    m = Brain()
    try:
        dataset = get("fresh.json")
        for k, a in selected.items():
            m.use(a)
            check()
            out[k] = {key: metrics(rows, m.full(rows)) for key, rows in dataset.items()}
        m.use(ZERO)
        for key, rows in dataset.items():
            assert m.full(rows) == out["base"][key]["scores"]
        save(
            f"schedule-{seed}.json",
            {
                "seed": seed,
                "results": out,
                "tag": tag,
                "snapshots": snapshots,
                "time": stamp(),
                "rollback": True,
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    measure(int(sys.argv[1]))
