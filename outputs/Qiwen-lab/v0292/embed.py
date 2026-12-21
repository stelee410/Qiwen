"""Unlabelled, name-masked Chinese clause embeddings from the local frozen model."""

import fcntl, json, sys, time
import numpy as np
from sense import extract, peak
from pathlib import Path
from io292 import write, sha

if __name__ == "__main__":
    p = Path(sys.argv[1])
    texts = json.load(sys.stdin)
    assert texts == sorted(set(texts))
    start = time.monotonic()
    with open("../../../work/follow/device.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x, pool, _, info = extract(texts)
    assert x.shape == (len(texts), 7680)
    np.savez(p, texts=np.array(texts), end=x[:, -2560:], pool=pool)
    write(
        p.with_suffix(".json"),
        dict(**info, sha=sha(p), seconds=time.monotonic() - start, peak=peak()),
    )
