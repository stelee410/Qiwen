"""Learn the boundary of an explicit concept, then induce a rule and train expert patches."""

import hashlib
import io
import json
import time

import numpy as np
from bench import usage
from weights import TOKENS

from benchmark import BUDGETS, SPLITS, Study, gate
from hierarchy import TOOLS, adapters, describe, dump, fit, restore
from syllabus import HERE


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def boundary(features, scene):
    x = np.asarray(features, "d")
    y = np.asarray(scene)
    if (
        x.ndim != 2
        or len(x) != len(y)
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("invalid lesson")
    if len(np.unique(y)) < 2:
        return None
    center = x.mean(0)
    z = norm(x - center)
    w = z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)), y * 2.0 - 1.0)
    return center, w


def classify(head, x, raw):
    if head is None:
        return raw
    center, w = head
    return 2 * ((np.asarray(x, "d") - center) @ w > 0).astype(int) + raw % 2


def train_lessons(x, examples):
    return boundary(x, [k // 2 for k, _, _ in examples]), fit(examples)


def encode(state):
    (center, w), model = state
    out = io.BytesIO()
    np.savez(out, center=center, w=w, patch=np.frombuffer(dump(model), dtype="u1"))
    return out.getvalue()


def decode(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        head = z["center"], z["w"]
        if any(v.shape != (2048,) or not np.isfinite(v).all() for v in head):
            raise ValueError("invalid head")
        return head, restore(z["patch"].tobytes())


def approved():
    blob = (HERE / "consolidated.npz").read_bytes()
    decision = json.loads((HERE / "validation.json").read_text())
    if (
        not decision["accepted"]
        or hashlib.sha256(blob).hexdigest() != decision["sha256"]
    ):
        raise ValueError("checkpoint is unapproved or has changed")
    return decode(blob)


def nearest(h, ids, x):
    center = h[ids].astype("d").mean(0)
    a = norm(h[ids] - center).reshape(len(ids), -1)
    b = norm(x - center).reshape(len(x), -1)
    return np.asarray(ids)[(b @ a.T).argmax(1)]


def lesson(ex, i, flip=False):
    raw, y, obs = ex.example(i, flip)
    # Only confirmed training examples carry teacher-provided scene labels.
    return 2 * int(ex.rows[i]["domain"] == "B") + raw % 2, y, obs


def run(ex):
    t = time.perf_counter()
    x = ex.h[:, 0]
    raw = ex.key.copy()
    pool = ex.pool
    examples = {i: lesson(ex, i) for i in pool}

    def learn(ids):
        return train_lessons(x[ids], [examples[i] for i in ids])

    blob = encode(learn(pool))
    head, model = decode(blob)
    keys = classify(head, x, raw)
    ex.key = keys
    options = adapters(model)
    ref = ex.assess(ex.ref, SPLITS[:2])
    new = ex.assess(options, SPLITS[:2])
    decision = {
        "accepted": gate(ref, new),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "rule": model[0],
        "before": ref,
        "after": new,
    }
    (HERE / "consolidated.npz").write_bytes(blob)
    (HERE / "validation.json").write_text(json.dumps(decision, indent=2))
    print("locked", decision["accepted"], model[0])
    full = ex.assess(options)
    diag = ex.diagnostics()
    reverse = ex.assess(adapters(fit([lesson(ex, i, True) for i in pool])))
    routing = ex.assess(ex.old_probe)
    frozen = json.loads((HERE / "results.json").read_text())["controls"]
    stats = {}
    for g, ids in ex.groups.items():
        want = [ex.rows[i]["want"] for i in ids]
        rule = [describe(model, int(keys[i]))["majority"] for i in ids]
        stats[g] = dict(
            n=len(ids),
            **{
                k: frozen[k][g]["hits"]
                for k in ("start", "replay", "nearest", "hierarchy")
            },
            new_scene_old_skills=routing[g]["hits"],
            rule_only=sum(a == b for a, b in zip(want, rule)),
            learned=full[g]["hits"],
            reverse_target=sum(
                p == [TOKENS[1 - TOOLS.index(a)]] * 2
                for a, p in zip(want, reverse[g]["pairs"])
            ),
            flips=sum(p != b for p, b in zip(full[g]["pairs"], reverse[g]["pairs"])),
            disagree=full[g]["disagree"],
            **diag[g],
        )
        print(g, stats[g])
    courses = []
    target = ex.groups["fresh"] + ex.groups["distractor"]
    for seed in range(180, 185):
        order = np.random.default_rng(seed).permutation(pool).tolist()
        rounds = []
        for n in BUDGETS:
            ids = sorted(order[:n])
            subj, trial = learn(ids)
            if n == 96 and encode((subj, trial)) != blob:
                raise ValueError("nondeterministic fit")
            ex.key = classify(subj, x, raw)
            result = full if n == 96 else ex.assess(adapters(trial), SPLITS[2:])
            neighbor = nearest(ex.h, ids, ex.h[target])
            rounds.append(
                {
                    "n": n,
                    "kind": trial[0]["kind"],
                    "learned": len(trial[1]),
                    "nearest": sum(
                        ex.rows[i]["want"] == ex.rows[j]["want"]
                        for i, j in zip(target, neighbor)
                    ),
                    "transfer": sum(result[g]["hits"] for g in ("fresh", "distractor")),
                    "old": result["old_exam"]["hits"],
                    "new": result["new_exam"]["hits"],
                }
            )
        courses.append({"seed": seed, "order": order, "rounds": rounds})
    curve = []
    for j, n in enumerate(BUDGETS):
        rows = [c["rounds"][j] for c in courses]
        curve.append(
            dict(
                n=n,
                interaction=sum(r["kind"] == "interaction" for r in rows),
                **{
                    k: sum(r[k] for r in rows) / len(rows)
                    for k in ("transfer", "nearest", "old", "new")
                },
                spread=[r["transfer"] for r in rows],
            )
        )
    print(curve)
    data = {
        "sha256": decision["sha256"],
        "stats": stats,
        "curve": curve,
        "courses": courses,
        "learned": full,
        "keys": keys.tolist(),
        "reverse": reverse,
        "scene_only": routing,
        "elapsed": time.perf_counter() - t,
        "usage": usage(),
    }
    (HERE / "v18.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    ex = Study()
    try:
        run(ex)
    finally:
        ex.rt.close()
