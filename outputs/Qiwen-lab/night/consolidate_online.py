"""Retrospective projection of individual end weights without task label or paired control access."""

import os
import sys
from pathlib import Path

import numpy as np
from bench import usage
from plastic22 import ZERO, Brain, metrics
from plastic22 import sha as ahash

from common_night import check, get, log, npwrite, save, sha, stamp
from drift import panel, reference
from drift_plan import BRANCHES, SEEDS
from transfer_test import matrix


def freeze():
    dest = Path("consolidate_plan.json")
    assert not dest.exists()
    save(
        dest,
        {
            "time": stamp(),
            "seeds": list(SEEDS),
            "branches": list(BRANCHES),
            "sources": {
                f: sha(f)
                for f in (
                    "drift_plan.json",
                    "drift_ref.json",
                    "../phase13/items.json",
                    "fresh.json",
                    "drift_panel.json",
                    "consolidate_online.py",
                    "transfer_test.py",
                )
            },
            "protocol": "Retrospective consolidation at 1000 only. Do not modify or select any original snapshot. Use 32 unlabeled guard_dev activations only. For each endpoint independently remove the component of the final delta in their row span. Compare to unmodified delta and a scalar shrinkage of equal Frobenius norm. No course ID, paired-control weights, labels or scores supplied to consolidation. All conditions scored on 112 drift probes and 64 earlier fresh probes. Compare the changed course against its corresponding no-change run for each method. Report guard losses vs factory separately for each set. Descriptive follow-up, not independent confirmation.",
            "criterion": "Mean improvement for targeted course on all three question variants, improved whole-pair count on both paraphrases, <5% paired collateral loss on each of three unaffected sections and <5% guard loss vs factory on both guard panels. Also compare to equal-norm scalar control. Average over eight interventions, do not count repeat orders as additional questions.",
        },
    )


def load_delta(seed, branch):
    stem = Path(f"drift-{seed}-{branch}-10.json")
    meta = get(stem)
    assert meta["plan"] == sha("drift_plan.json") and meta["verified"] == 112
    assert meta["sha"] == sha(stem.with_suffix(".npz"))
    with np.load(stem.with_suffix(".npz")) as z:
        delta = z["delta"]
    assert ahash(delta) == meta["trace"][-1]["hash"]
    return delta, meta


def consolidate(raw, x):
    # Only experts used in anchor rows need a correction.
    ids = np.unique(x["ids"])
    design = matrix(x, ids)
    gram = design @ design.T
    assert np.linalg.matrix_rank(gram) == len(gram)
    coeff = raw[ids].astype("d").ravel()
    correction = design.T @ np.linalg.solve(gram, design @ coeff)
    projected = raw.copy()
    projected[ids] = (coeff - correction).reshape(-1, 512)
    residual = float(np.max(np.abs(design @ projected[ids].ravel())))
    assert residual < 1e-3
    scale = float(
        np.linalg.norm(projected.astype("d")) / np.linalg.norm(raw.astype("d"))
    )
    assert 0 < scale <= 1 + 1e-8
    matched = (scale * raw.astype("d")).astype("f")
    np.testing.assert_allclose(
        np.linalg.norm(matched), np.linalg.norm(projected), rtol=1e-5
    )
    return {"raw": raw, "projected": projected, "matched": matched}, {
        "scale": scale,
        "residual": residual,
        "rank": len(gram),
    }


def run(seed):
    check()
    dst = Path(f"consolidate-{seed}.json")
    plan = get("consolidate_plan.json")
    assert not dst.exists() and seed in plan["seeds"]
    assert all(sha(name) == tag for name, tag in plan["sources"].items())
    m = Brain()
    try:
        m.use(ZERO)
        prompts = get("../phase13/items.json")["guard_dev"]
        probes = [m.probe(r["question"], r["q"]) for r in prompts]
        assert len(probes) == 32
        anchors = {k: np.stack([r[k] for r in probes]) for k in ("x", "ids", "p")}
        archive = dict(anchors)
        info = {}
        candidates = {}
        original = {}
        for b in plan["branches"]:
            check()
            raw, meta = load_delta(seed, b)
            candidates[b], info[b] = consolidate(raw, anchors)
            info[b]["source"] = meta["sha"]
            original[b] = meta["results"]
            for k in ("projected", "matched"):
                archive[f"{b}_{k}"] = candidates[b][k]
        data = panel()
        tails, base = reference(m, data)
        for k, rows in get("fresh.json").items():
            check()
            buf = [m.probe(r["question"], r["q"]) for r in rows]
            tails[k] = np.stack([r["tail"] for r in buf])
            direct = [r["pair"].tolist() for r in buf]
            assert direct == m.repeat(tails[k])
            data[k] = rows
            base[k] = metrics(rows, direct)
        output = {}
        checked = 0
        for b, arms in candidates.items():
            output[b] = {}
            for k, weights in arms.items():
                check()
                m.use(weights)
                trials = {}
                for label, rows in data.items():
                    check()
                    scores = m.repeat(tails[label])
                    if k == "raw" and label in original[b]:
                        assert scores == original[b][label]["scores"]
                    else:
                        # One paired case per panel, changing positions across branches.
                        pos = 2 * plan["branches"].index(b)
                        assert scores[pos : pos + 2] == m.full(rows[pos : pos + 2])
                        checked += 2
                    trials[label] = metrics(rows, scores)
                output[b][k] = trials
                log("consolidation", seed, b, k, [s["hits"] for s in trials.values()])
        m.use(ZERO)
        for label, expected in base.items():
            assert m.repeat(tails[label]) == expected["scores"]
        npwrite(dst.with_suffix(".npz"), **archive)
        save(
            dst,
            {
                "time": stamp(),
                "seed": seed,
                "pid": os.getpid(),
                "plan": sha("consolidate_plan.json"),
                "sha": sha(dst.with_suffix(".npz")),
                "details": info,
                "results": output,
                "factory": base,
                "verified": checked,
                "rollback": True,
                "memory": usage(),
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        run(int(sys.argv[1]))
