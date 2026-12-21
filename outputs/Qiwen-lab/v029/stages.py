"""Exploratory paired replay. Only change when local context acts on the candidate set."""

from pathlib import Path

import numpy as np

from learn import data, features, grade, infer, signals
from measure import read, write


def run():
    base = Path("learned")
    rows, _ = grade(base)
    _, bank, qs, obs, _ = data()
    cos, top = signals(base)
    with np.load(base / "check.npz") as z:
        votes = dict(
            zip(map(tuple, read(base / "pairs.json")), z["scores"], strict=True)
        )
    joint = read(base / "units.json")["joint"]
    results = {}
    for mode in ["ignore", "one", "late", "early", "early_cut"]:
        outcomes = []
        for r in rows:
            q = qs.index(r["query"])
            candidates = list(map(int, top[q]))
            if mode == "one":
                candidates = candidates[:1]
            if mode.startswith("early"):
                candidates = [k for k in candidates if obs[k] == r["ctx"]]
            j = max(candidates, key=lambda k: cos[q, k], default=None)
            if j is not None and mode != "ignore" and obs[j] != r["ctx"]:
                j = None
            if j is not None:
                x = features(cos[q, j], votes[(bank[j], qs[q])])
                if infer(joint, x) < 0.5 or (mode == "early_cut" and x[0] < 0.54):
                    j = None
            if mode == "early":
                assert j == r["pred"]["joint"]
            outcomes.append(
                dict(
                    title=r["title"],
                    kind=r["kind"],
                    out=j,
                    hit=j is not None and j == r["gold"],
                    error=j is not None and j != r["gold"],
                )
            )
        t = {}
        for kind in ["true", "changed", "swapped", "shared"]:
            group = [x for x in outcomes if x["kind"] == kind]
            t[kind] = {k: sum(x[k] for x in group) for k in ["hit", "error"]}
        shared = [x for x in outcomes if x["kind"] == "shared"]
        t["both"] = sum(
            a["hit"] and b["hit"]
            for a, b in zip(shared[::2], shared[1::2], strict=True)
        )
        results[mode] = t
    return results


if __name__ == "__main__":
    write("stages.json", run())
