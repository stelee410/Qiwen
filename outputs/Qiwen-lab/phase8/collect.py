import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from bench import swap, usage
from native7 import REV, Experiment, Tap

from cases import cases

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / "work/phase8"


def collect():
    WORK.mkdir(exist_ok=True, parents=True)
    rows = cases()
    start = time.perf_counter()
    m = Experiment(146)
    try:
        layer = m.model.layers[-1]
        hook = layer.post_attention_layernorm = Tap(layer.post_attention_layernorm)
        hook.enabled = True
        features = []
        for i, r in enumerate(rows):
            for order in (0, 1):
                f = m.one(r["q"], order)
                f["h"] = np.asarray(hook.x.view(mx.uint16)).copy()
                features.append(f)
            if (i + 1) % 32 == 0:
                print(i + 1, round(time.perf_counter() - start, 2))
        np.savez(
            WORK / "raw.npz",
            d=m.d,
            **{k: np.stack([f[k] for f in features]) for k in features[0]},
        )
        meta = {
            "revision": REV,
            "chunk": m.chunk,
            "seconds": time.perf_counter() - start,
            "usage": usage(),
            "swap": swap(),
            "rows": rows,
        }
        (HERE / "cases.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        print(meta["seconds"], meta["usage"])
    finally:
        m.close()


if __name__ == "__main__":
    collect()
