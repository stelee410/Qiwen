"""One fresh plastic network, using only teaching data and unlabeled cues."""

import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np
from plastic import fit, predict

from measure import sha, write
from sense import extract, peak


def main(path):
    start = time.monotonic()
    teach, labels, queries = json.load(sys.stdin)
    with open("../../../work/follow/device.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x, bank, b, info = extract(teach)
        w, loss = fit(x, b, labels)
        np.savez(path / "plastic.npz", **w)
        del w
        x, pool, _, _ = extract(queries)
        with np.load(path / "plastic.npz") as z:
            logits = predict(dict(z), x)[:, 4:]
        np.savez(path / "features.npz", bank=bank, pool=pool, logits=logits)
    write(
        path / "train.json",
        dict(
            **info,
            loss=loss,
            seconds=time.monotonic() - start,
            peak_bytes=peak(),
            features=sha(path / "features.npz"),
            network=sha(path / "plastic.npz"),
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
