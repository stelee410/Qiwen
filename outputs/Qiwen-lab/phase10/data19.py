import hashlib
import json

import numpy as np

from collect19 import spec
from learner19 import Pool
from tasks19 import ROOT, WORK, digest, rows

PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
PARTS = ["pool", "val", "exam", "mail", "image"]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def get(part):
    if part not in PARTS:
        raise KeyError(part)
    all_rows = rows()
    data = [r for r in all_rows if r["split"] == part or r["task"] == part]
    with np.load(WORK / (part + ".npz"), allow_pickle=False) as f:
        if (
            f["spec"].item() != digest(spec(all_rows))
            or f["pair"].shape != (len(data), 4, 2)
            or f["h"].shape != (len(data), 4, 2048)
        ):
            raise ValueError("cache mismatch")
        return data, f["pair"], f["h"]


def pool_data():
    data, pair, h = get("pool")
    if any(r["split"] != "pool" or r["task"] != "remind" for r in data):
        raise ValueError("holdout")
    return Pool.make([r["q"] for r in data], pair), h


def order_for(seed, arm, n):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()
    if arm == "block":
        # Privileged grouping control: random group sequence with all 8 variants contiguous.
        groups = list(dict.fromkeys(i // 8 for i in order))
        order = sorted(order, key=lambda k: groups.index(k // 8))
    return order


def signature():
    return digest(
        {
            "config": spec(rows()),
            "protocol": PROTOCOL,
            "learner": sha((ROOT / "learner19.py").read_bytes()),
        }
    )
