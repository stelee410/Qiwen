"""Grouped evaluation. Reuse frozen inputs. Real MoE, RMS norm and vocab for every skill decision."""

import hashlib
import json
import time

import mlx.core as mx
import numpy as np
from bench import swap, usage
from weights import REV, TOKENS, Runtime, bank, train

from hierarchy import (
    START,
    TOOLS,
    adapters,
    concepts,
    dump,
    fit,
    observation,
    restore,
)
from semantic import AXES
from syllabus import HERE, WORK, fingerprint, syllabus

BUDGETS = [4, 8, 12, 16, 24, 40, 64, 96]
SPLITS = ["old_val", "new_val", "old_exam", "new_exam", "fresh", "distractor"]


def scores(rows, idx, pairs):
    ok = [
        p == [TOKENS[TOOLS.index(rows[i]["want"])]] * 2
        for i, p in zip(idx, pairs, strict=True)
    ]
    return {
        "n": len(idx),
        "hits": sum(ok),
        "ok": ok,
        "disagree": sum(p[0] != p[1] for p in pairs),
        "pairs": pairs,
    }


def gate(ref, new):
    return (
        all(new[k]["hits"] >= ref[k]["hits"] for k in ("old_val", "new_val"))
        and sum(new[k]["hits"] - ref[k]["hits"] for k in ("old_val", "new_val")) > 0
        and sum(a and not b for a, b in zip(ref["old_val"]["ok"], new["old_val"]["ok"]))
        <= 1
    )


class Study:
    def __init__(self):
        self.rows = syllabus()
        meta = json.loads((HERE / "capture.json").read_text())
        if (
            meta["revision"] != REV
            or meta["data_sha"] != fingerprint(self.rows)
            or json.dumps(meta["axes"]) != json.dumps(AXES)
        ):
            raise ValueError("cache mismatch")
        with np.load(WORK / "signals.npz") as z:
            self.key = concepts(z["pair"])
            self.raw_pair = z["pair"]
            self.h = z["h"]
            self.held = z["tails"]
            self.base_suffix = z["suffix"]
        self.rt = rt = Runtime()
        rt.h = mx.concatenate([rt.h, mx.array(self.held).view(mx.bfloat16)], axis=0)
        mx.eval(rt.h)
        self.groups = {
            k: [i for i, r in enumerate(self.rows) if r["split"] == k] for k in SPLITS
        }
        self.pool = rt.groups["feedback"]
        self.ref = [bank(START)] * 4
        self.old_probe = [
            bank((START[0], np.zeros(2048, "f"), float(1 - 2 * (k // 2))))
            for k in range(4)
        ]
        for i in range(304, 400):
            if (
                rt.one(i, None)
                != self.base_suffix[2 * (i - 304) : 2 * (i - 304) + 2].tolist()
            ):
                raise ValueError("bad cached forward")

    def example(self, i, flip=False):
        if i not in self.pool:
            raise ValueError("held out")
        raw = {
            k: self.rt.raw[k][2 * i : 2 * i + 2] for k in ("x", "p", "ids", "g", "u")
        }
        tool = self.rows[i]["want"]
        if flip:
            tool = TOOLS[1 - TOOLS.index(tool)]
        return observation(self.key[i], tool, raw, self.rt.d)

    def assess(self, options, groups=SPLITS):
        out = {}
        for group in groups:
            idx = self.groups[group]
            pairs = [self.rt.one(i, options[self.key[i]]) for i in idx]
            out[group] = scores(self.rows, idx, pairs)
        return out

    def nearest(self):
        # Literal episode retrieval with the same semantic pass, no rule induction.
        x = self.h.astype("d")
        x -= x[self.pool].mean(0)
        x /= np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)
        x = x.reshape(len(x), -1)
        out = {}
        for g, idx in self.groups.items():
            neighbor = np.asarray(self.pool)[(x[idx] @ x[self.pool].T).argmax(1)]
            out[g] = {
                "n": len(idx),
                "hits": sum(
                    self.rows[i]["want"] == self.rows[j]["want"]
                    for i, j in zip(idx, neighbor)
                ),
                "ids": neighbor.tolist(),
            }
        return out

    def diagnostics(self):
        out = {}
        for k, idx in self.groups.items():
            actual = self.key[idx]
            scene = np.array([int(self.rows[i]["domain"] == "B") for i in idx])
            clock = np.array([int(not self.rows[i]["timed"]) for i in idx])
            out[k] = {
                "scene": int((scene == actual // 2).sum()),
                "clock": int((clock == actual % 2).sum()),
                "both": int((scene * 2 + clock == actual).sum()),
            }
        return out


def run():
    before = swap()
    start = time.perf_counter()
    ex = Study()
    try:
        pool = ex.pool
        confirmed = [ex.example(i) for i in pool]
        model = fit(confirmed)
        blob = dump(model)
        restored = restore(blob)
        options = adapters(restored)
        validation = SPLITS[:2]
        ref = ex.assess(ex.ref, validation)
        new = ex.assess(options, validation)
        accepted = gate(ref, new)
        (HERE / "candidate.npz").write_bytes(blob)
        decision = {
            "accepted": accepted,
            "sha256": hashlib.sha256(blob).hexdigest(),
            "rule": model[0],
            "validation_before": ref,
            "validation_after": new,
        }
        (HERE / "decision.json").write_text(json.dumps(decision, indent=2))
        print("locked", accepted, model[0])
        # Same 96 feedback cases using the previous single router + 128 replay anchors.
        old = train(START, [ex.rt.anchor, *[ex.rt.example(i) for i in pool]])
        controls = {
            "start": ex.assess(ex.ref),
            "replay": ex.assess([bank(old)] * 4),
            "scene_only": ex.assess(ex.old_probe),
            "hierarchy": ex.assess(options),
            "reverse": ex.assess(adapters(fit([ex.example(i, True) for i in pool]))),
            "nearest": ex.nearest(),
        }
        for method, results in controls.items():
            print(method, [v["hits"] for v in results.values()])
        courses = []
        for seed in range(180, 185):
            order = np.random.default_rng(seed).permutation(pool).tolist()
            rounds = []
            for budget in BUDGETS:
                ids = sorted(order[:budget])
                trial = fit([confirmed[i] for i in ids])
                if budget == 96 and dump(trial) != blob:
                    raise AssertionError("refit mismatch")
                result = (
                    controls["hierarchy"]
                    if budget == 96
                    else ex.assess(adapters(trial), SPLITS[2:])
                )
                rounds.append(
                    {
                        "count": budget,
                        "rule": trial[0],
                        "learned": len(trial[1]),
                        "scores": {g: result[g]["hits"] for g in SPLITS[2:]},
                    }
                )
            courses.append({"seed": seed, "order": order, "rounds": rounds})
            print(seed, round(time.perf_counter() - start, 2))
        result = {
            "controls": controls,
            "diagnostic": ex.diagnostics(),
            "keys": ex.key.tolist(),
            "courses": courses,
            "seconds": time.perf_counter() - start,
            "usage": usage(),
            "swap": [before, swap()],
        }
        (HERE / "results.json").write_text(json.dumps(result))
    finally:
        ex.rt.close()


if __name__ == "__main__":
    run()
