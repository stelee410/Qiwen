"""Counterfactual feedback tests, and order sensitivity. Never change the main checkpoint."""

import numpy as np

from capture22 import read
from dataset22 import ROOT, digest
from plastic22 import ZERO, Brain, eligible, fit, load_signals, lost, metrics, save, sha


def run():
    rows = read()
    d = load_signals(rows)
    m = Brain()
    try:
        d["final"] = {
            "tail": [m.probe(r["question"], r["q"])["tail"] for r in rows["final"]]
        }
        y = np.array([r["y"] for r in rows["train"]])
        flip = np.repeat(np.random.default_rng(22).integers(2, size=100), 2)
        scenarios = {
            "frozen": y,
            "reverse": 1 - y,
            "random": y ^ flip,
            **{str(s): y for s in (22, 23, 24)},
        }
        runs = {}
        for name, target in scenarios.items():
            teach = np.arange(100)
            if name.isdigit():
                np.random.default_rng(int(name)).shuffle(teach)
            ids = np.array([[2 * i, 2 * i + 1] for i in teach]).ravel()
            trace = []
            best = -1
            selected = 0
            for t in range(101):
                ix = ids[: 2 * t]
                a = fit(d["train"], ix, target[ix]) if t and name != "frozen" else ZERO
                m.use(a)
                if t % 10:
                    continue
                p = {"round": t, "hash": sha(a)}
                for split in ["dev", "guard_dev", "transfer", "guard"]:
                    p[split] = metrics(rows[split], m.repeat(d[split]["tail"]))
                delta = (
                    lost(rows["guard_dev"], trace[0]["guard_dev"], p["guard_dev"])
                    if t
                    else 0
                )
                if eligible(p["dev"]["hits"], best, delta):
                    selected = t
                    best = p["dev"]["hits"]
                    chosen = a
                trace.append(p)
            final = metrics(rows["final"], m.repeat(d["final"]["tail"]))
            m.use(chosen)
            retained = metrics(rows["final"], m.repeat(d["final"]["tail"]))
            print(
                name,
                [z["transfer"]["hits"] for z in trace],
                selected,
                final["hits"],
                retained["hits"],
            )
            runs[name] = {
                "order": teach.tolist(),
                "labels": target.tolist(),
                "curve": trace,
                "selected": selected,
                "final": final,
                "retained": retained,
            }
        save(ROOT / "controls.json", {"dataset": digest(rows), "runs": runs})
    finally:
        m.close()


if __name__ == "__main__":
    run()
