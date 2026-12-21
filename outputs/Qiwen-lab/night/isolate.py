"""Hold one 128-slot model fixed and vary prefill length to match smaller configurations."""

import os

import numpy as np
from capture22 import read
from plastic22 import Brain

from common_night import check, get, log, save, sha, stamp


def run():
    check()
    meta = get("main-31-10.json")
    assert sha("main-31-10.npz") == meta["sha"]
    with np.load("main-31-10.npz") as z:
        a = z["keep"]
    evidence = {}
    data = read()
    m = Brain()
    try:
        for chunk, seed in [(16, 31), (10, 32), (7, 33)]:
            check()
            ref = get(f"extra-{seed}.json")
            assert ref["sha"] == meta["sha"] and min(16, ref["slots"] // 8) == chunk
            m.chunk = chunk
            m.use(a)
            out = {k: m.full(data[k]) for k in ("transfer", "guard")}
            equal = sum(
                row == r
                for k in out
                for row, r in zip(out[k], ref["scores"][k], strict=True)
            )
            log("128 slots", chunk, "vs", ref["slots"], equal)
            evidence[str(chunk)] = {
                "ref": seed,
                "slots": ref["slots"],
                "equal": equal,
                "scores": out,
            }
    finally:
        m.close()
    save(
        "prefill.json",
        {
            "time": stamp(),
            "comparisons": evidence,
            "pid": os.getpid(),
            "digest": meta["sha"],
        },
    )


if __name__ == "__main__":
    run()
