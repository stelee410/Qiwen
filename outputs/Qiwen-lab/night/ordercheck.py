"""Hold the individual teaching examples, replacement decisions, and slot identities constant."""

import sys
from pathlib import Path

import numpy as np
from plastic22 import ZERO, Brain, metrics
from plastic22 import sha as ahash

from common_night import check, get, save, sha, stamp


def matched_steps(seed):
    steps = get(f"mix-{seed}-00.json")["steps"]
    assert len(steps) == 1000 and sorted(s[0] for s in steps) == list(range(1000))
    first = (seed - 46) % 4
    ordered = sorted(steps, key=lambda step: (step[0] // 250 - first) % 4)
    assert all(idx // 250 == slot // 16 for idx, slot, *_ in ordered)
    return [s[:3] for s in ordered]


def evaluate(seed):
    from learn import refit

    check()
    tag = sha("blind.json")
    assert tag == get("plan.json")["blind"]
    data = get("blind.json")
    snapshots = {}
    variants = {}
    for mode in ("mix", "matched"):
        path = Path(f"{mode}-{seed}-00.json")
        meta = get(path)
        assert meta["sha"] == sha(path.with_suffix(".npz"))
        snapshots[mode] = meta["sha"]
        with np.load(path.with_suffix(".npz")) as z:
            variants[mode] = z["keep"]
            bank = {k: z[k] for k in z.files if k not in ("keep", "current")}
        if mode == "mix":
            first = bank
            candidate = meta["trace"][-1]["candidate"]
        else:
            assert [s[:3] for s in meta["steps"]] == matched_steps(seed)
            assert candidate == meta["trace"][-1]["candidate"]
            for key, value in bank.items():
                np.testing.assert_array_equal(first[key], value)
    variants["common"] = refit(bank)
    reference = refit(first)
    assert ahash(variants["common"]) == ahash(reference)
    m = Brain()
    try:
        scores = {}
        for k, a in variants.items():
            check()
            m.use(a)
            scores[k] = metrics(data, m.full(data))
        m.use(ZERO)
        scores["base"] = metrics(data, m.full(data))
        assert scores["base"] == get(f"eval35-{seed}.json")["results"]["base"]["blind"]
        save(
            f"ordercheck-{seed}.json",
            {
                "seed": seed,
                "time": stamp(),
                "tag": tag,
                "snapshots": snapshots,
                "results": scores,
                "common": ahash(reference),
                "keys": bank["keys"].tolist(),
                "identical": True,
                "rollback": True,
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    evaluate(int(sys.argv[1]))
