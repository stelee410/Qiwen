"""One subject, B/C identical until shutdown. A is evaluated with no update."""

import os
import time

import numpy as np
from bench import REV, swap, usage

from capture22 import read
from dataset22 import ROOT, digest
from plastic22 import (
    ZERO,
    Brain,
    checkpoint,
    eligible,
    fit,
    load_signals,
    lost,
    metrics,
    save,
    sha,
)


def study():
    rows = read()
    signals = load_signals(rows)
    tag = digest(rows)
    m = Brain()
    started = time.monotonic()
    try:
        if not np.array_equal(m.direction, signals["train"]["direction"]):
            raise RuntimeError("direction")
        trace = []
        steps = []
        output = {
            "dataset": tag,
            "pid": os.getpid(),
            "rev": REV,
            "curve": trace,
            "rounds": steps,
            "swap_before": swap(),
        }
        best = -1
        snap = ZERO.copy()
        a = ZERO.copy()
        for t in range(101):
            if t:
                then = time.monotonic()
                train = rows["train"][: 2 * t]
                tail = signals["train"]["tail"][2 * t - 2 : 2 * t]
                before = m.repeat(tail)
                a = fit(signals["train"], np.arange(2 * t), [r["y"] for r in train])
                m.use(a)
                after = m.repeat(tail)
                steps.append(
                    {
                        "round": t,
                        "before": before,
                        "after": after,
                        "elapsed": time.monotonic() - then,
                        "hash": sha(a),
                    }
                )
            if t % 10:
                continue
            # Select exclusively with development labels. Evaluation is read-only.
            point = {
                "round": t,
                "hash": sha(a),
                "experts": int(np.any(a != 0, axis=1).sum()),
            }

            def evaluate(split, t=t):
                pairs = m.repeat(signals[split]["tail"])
                if not t and pairs != signals[split]["pair"].tolist():
                    raise RuntimeError("baseline mismatch")
                return metrics(rows[split], pairs)

            point["dev"] = evaluate("dev")
            point["guard_dev"] = evaluate("guard_dev")
            h = point["dev"]["hits"]
            loss = (
                lost(rows["guard_dev"], trace[0]["guard_dev"], point["guard_dev"])
                if t
                else 0
            )
            point["guard_dev_loss"] = loss
            if eligible(h, best, loss):
                best = h
                snap = a.copy()
                output["selected"] = t
                output["checksum"] = checkpoint(ROOT / "consolidated.npz", snap, t, tag)
            point["best"] = output["selected"]
            for split in ["transfer", "guard"]:
                point[split] = evaluate(split)
            point["loss"] = (
                lost(rows["guard"], trace[0]["guard"], point["guard"]) if t else 0
            )
            point["speed"] = m.speed()
            point["memory"] = usage()
            point["seconds"] = time.monotonic() - started
            trace.append(point)
            print(
                "round",
                t,
                "dev",
                h,
                "lossDev",
                loss,
                "selected",
                point["best"],
                "transfer",
                point["transfer"]["hits"],
                "guard",
                point["guard"]["hits"],
                "speed",
                round(point["speed"]["tps"], 1),
                "seconds",
                round(point["seconds"], 1),
            )
        # Sealed until policy is locked. B100 does not get serialized as a resumable state.
        output["endpoints"] = {}
        for name, weights, index in [
            ("B", a, 10),
            ("C", snap, output["selected"] // 10),
            ("A", ZERO, 0),
        ]:
            m.use(weights)
            end = {}
            for split in ("transfer", "guard", "final"):
                # Independent, full-sequence checks, including sorted and unsorted expert paths.
                values = m.full(rows[split])
                end[split] = metrics(rows[split], values)
                if split != "final" and values != trace[index][split]["scores"]:
                    raise RuntimeError(f"full mismatch {name} {split}")
            output["endpoints"][name] = end
            print("full", name, {k: v["hits"] for k, v in end.items()})
        output["swap_after"] = swap()
        output["memory"] = usage()
        save(ROOT / "live.json", output)
    finally:
        m.close()


if __name__ == "__main__":
    study()
