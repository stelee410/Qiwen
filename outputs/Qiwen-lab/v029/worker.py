"""Independent, label-free feature and pair scoring workers."""

import fcntl
import json
import sys
import time
from pathlib import Path
import numpy as np
from sense import extract, peak
from plastic import predict


def main(mode, path):
    inputs = json.load(sys.stdin)
    start = time.monotonic()
    with open("../../../work/follow/device.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == "check":
            qs = [
                f"档案：{a}\n陈述：{b}\n{options}"
                for a, b in inputs
                for options in ("A.支持 B.证据不足", "A.证据不足 B.支持")
            ]
            _, _, z, info = extract(qs, check=True)
            scores = (z[:, 0] - z[:, 1]).reshape(-1, 2) * [1, -1]
            np.savez(path, scores=scores)
        else:
            x, pool, _, info = extract(inputs + ["资料分拣。", "7 加 1 等于几？"])
            logits = []
            if mode == "query":
                for j in range(6):
                    with np.load(
                        f"../v028/first/weights/{j}.npz", allow_pickle=False
                    ) as w:
                        logits.append(predict(dict(w), x[:-2])[:, 4:])
            np.savez(path, pool=pool[:-2], logits=logits)
    print(
        json.dumps(
            dict(
                mode=mode,
                n=len(inputs),
                seconds=time.monotonic() - start,
                peak_bytes=peak(),
                **info,
            )
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
