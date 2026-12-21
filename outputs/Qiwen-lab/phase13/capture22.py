"""Frozen, single-stream signal extraction. No online fitting or use of labels here."""

import json
import os
import time

import numpy as np
from bench import REV, usage
from compact21 import Compact

from dataset22 import ROOT, WORK, dataset, digest


def read():
    rows = json.loads((ROOT / "items.json").read_text())
    plan = json.loads((ROOT / "plan.json").read_text())
    if digest(rows) != plan["dataset"] or rows != dataset():
        raise ValueError("split changed")
    return rows


def collect():
    rows = read()
    m = Compact()
    try:
        start = time.monotonic()
        for key in ("train", "dev", "guard_dev", "transfer", "guard"):
            z = []
            for i, row in enumerate(rows[key]):
                item = m.probe(row["question"], row["q"])
                if m.replay(item["tail"]).tolist() != item["pair"].tolist():
                    raise RuntimeError("replay mismatch")
                z.append(item)
                if (i + 1) % 32 == 0:
                    print(key, i + 1, round(time.monotonic() - start, 2))
            fields = ["pair", "tail"] + (
                ["x", "p", "ids", "u"] if key == "train" else []
            )
            np.savez(
                WORK / f"{key}.npz",
                **{k: np.stack([r[k] for r in z]) for k in fields},
                direction=m.direction,
                sha=digest(rows),
                rev=REV,
            )
        (ROOT / "capture.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "dataset": digest(rows),
                    "rev": REV,
                    "memory": usage(),
                    "seconds": time.monotonic() - start,
                },
                indent=2,
            )
        )
    finally:
        m.close()


if __name__ == "__main__":
    collect()
