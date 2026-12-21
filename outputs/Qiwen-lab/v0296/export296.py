"""Export just the fixed formal checkpoint. The gate is not used for decisions."""

import numpy as np
from io292 import read, write, sha

with (
    np.load("../v0295/research.npz", allow_pickle=False) as previous,
    np.load("formal/weights_1.2.npz", allow_pickle=False) as snapshots,
):
    state = dict(previous)
    state["adapter"] = snapshots["auto"][0]
    np.savez("research.npz", **state)
write(
    "research.json",
    dict(
        seed=29600,
        eta=1.2,
        arm="auto",
        sha=sha("research.npz"),
        passed=all(read("formal/summary.json")["criteria"].values()),
        deployed=False,
    ),
)
