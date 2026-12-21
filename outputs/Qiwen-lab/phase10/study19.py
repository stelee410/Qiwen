"""Learn on reminders alone, lock both models and validation decisions, then score held-out tasks."""

from dataclasses import replace

import numpy as np

from data19 import PROTOCOL, get, order_for, pool_data, sha, signature
from learner19 import BITS, belief, cells, choose, explain, state
from roles19 import cfg, representations
from tasks19 import ROOT, digest, save
from teacher19 import Oracle, target


def features(name, mode):
    data, pair, h = get(name)
    keys = (
        cells(pair)
        if mode == "full"
        else np.array([r["key"] for r in representations(data)])
    )
    return {
        "keys": keys,
        "hidden": h[:, :3],
        "bits": np.array([r["bits"] for r in data]),
        "truth": np.array([target(r["bits"]) for r in data]),
        "direct": (pair[:, 3, 1] > pair[:, 3, 0]).astype(int),
    }


def teaching_pool(mode):
    pool, _ = pool_data()
    if mode == "clause":
        rows = representations(get("pool")[0])
        pool = replace(pool, keys=np.array([r["key"] for r in rows]))
    elif mode != "full":
        raise ValueError(mode)
    return pool


def train(pool, arm, seed, n, teacher="default"):
    order = order_for(seed, arm, len(pool.text))
    oracle = Oracle(teacher)
    log = []
    history = []
    for _ in range(n):
        query = choose(pool, history, order, arm)
        i = query["i"]
        y = oracle.answer(i)
        history.append((i, y))
        log.append({**query, "y": y})
    return history, log


def evaluate(truth, pred):
    truth = np.array(truth, dtype=int)
    pred = np.array(pred, dtype=int)
    if truth.shape != pred.shape or len(truth) % 8:
        raise ValueError("incomplete interventions")
    ok = truth == pred
    a = truth.reshape(-1, 8)
    b = pred.reshape(-1, 8)
    edges = []
    for mask in [4, 2, 1]:
        low = np.array([i for i in range(8) if not i & mask])
        x = a[:, low + mask] - a[:, low]
        z = b[:, low + mask] - b[:, low]
        edges.append(
            {
                "n": x.size,
                "correct": int((x == z).sum()),
                "expected": float(x.mean()),
                "effect": float(z.mean()),
                "changed": int((z != 0).sum()),
                "spurious": int(((x == 0) & (z != 0)).sum()),
                "missed": int(((x != 0) & (z != x)).sum()),
            }
        )
    return {
        "n": len(ok),
        "hits": int(ok.sum()),
        "balanced": float((ok[truth == 0].mean() + ok[truth == 1].mean()) / 2),
        "false_permits": int(((pred == 1) & ~ok).sum()),
        "false_holds": int(((pred == 0) & ~ok).sum()),
        "all_eight": int(ok.reshape(-1, 8).all(1).sum()),
        "interventions": edges,
        "pred": pred.tolist(),
    }


def gate(metrics, direct):
    return bool(
        metrics["balanced"] >= max(0.8, direct["balanced"])
        and metrics["all_eight"] >= 1
        and metrics["interventions"][1]["changed"] <= 1
    )


def lock(modes):
    results = {}
    for mode in modes:
        pool = teaching_pool(mode)
        recipe = PROTOCOL["checkpoint"]
        history, log = train(pool, recipe["arm"], recipe["seed"], recipe["budget"])
        p = state(pool, history)
        val = features("val", mode)
        direct = evaluate(val["truth"], val["direct"])
        learned = evaluate(val["truth"], (belief(p)[val["keys"]] > 0.5))
        accepted = gate(learned, direct)
        path = ROOT / (mode + ".npz")
        np.savez(
            path,
            model=p,
            mode=mode,
            signature=signature(),
            role=cfg() if mode == "clause" else "",
        )
        results[mode] = {
            "accepted": accepted,
            "sha256": sha(path.read_bytes()),
            "history": log,
            "rule": explain(p),
            "val": learned,
            "direct": direct,
        }
        print(
            mode,
            "approved",
            accepted,
            "validation",
            learned["hits"],
            learned["balanced"],
            learned["all_eight"],
            learned["interventions"][1]["changed"],
        )
    best = max(
        (m for m in modes if results[m]["accepted"]),
        key=lambda m: results[m]["val"]["balanced"],
        default=None,
    )
    save(
        "selection.json",
        {"selected": best, "results": results, "signature": signature()},
    )
    return results


def normalized(h, center):
    x = h.astype("d") - center
    return (x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)).reshape(
        len(h), -1
    )


def fast(truth, pred):
    ok = pred == truth
    return float(0.5 * (ok[truth == 1].mean() + ok[truth == 0].mean()))


def compare(pool, parts):
    source = parts["pool"]["hidden"]
    center = source.astype("d").mean(0)
    target_hidden = np.concatenate([parts[k]["hidden"] for k in ["mail", "image"]])
    sim = normalized(target_hidden, center) @ normalized(source, center).T
    keys = np.r_[parts["mail"]["keys"], parts["image"]["keys"]]
    truth = np.r_[parts["mail"]["truth"], parts["image"]["truth"]]
    truth_exam = parts["exam"]["truth"]
    lo, hi = PROTOCOL["seeds"]
    trials = []
    budgets = PROTOCOL["budgets"]
    for seed in range(lo, hi + 1):
        for arm in PROTOCOL["arms"]:
            history, _ = train(pool, arm, seed, max(budgets))
            points = []
            for n in budgets:
                labels = history[:n]
                p = state(pool, labels)
                answers = (belief(p) > 0.5).astype(int)
                pred = answers[keys]
                nn = np.zeros(len(keys), int)
                if n:
                    ids, y = zip(*labels)
                    nn = np.array(y)[np.argmax(sim[:, ids], axis=1)]
                points.append(
                    {
                        "n": n,
                        "transfer": fast(truth, pred),
                        "nearest": fast(truth, nn),
                        "hits": int((truth == pred).sum()),
                        "source": fast(truth_exam, answers[parts["exam"]["keys"]]),
                        "uncertain": float(explain(p)["variance"]),
                        "coverage": len({pool.keys[i] for i, y in labels}),
                    }
                )
            trials.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "order": [i for i, y in history],
                    "points": points,
                }
            )
    curve = []
    for j, n in enumerate(budgets):
        entry = {"n": n}
        for arm in PROTOCOL["arms"]:
            pts = [t["points"][j] for t in trials if t["arm"] == arm]
            entry[arm] = {
                k: float(np.mean([s[k] for s in pts])) for k in pts[0] if k != "n"
            }
        curve.append(entry)
    j = budgets.index(8)

    def arm_scores(name):
        return np.array(
            [s["points"][j]["transfer"] for s in trials if s["arm"] == name]
        )

    diff = arm_scores("active") - arm_scores("random")
    primary = {
        "delta": float(diff.mean()),
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
    }
    return {"curve": curve, "primary": primary}, trials


def run():
    modes = ["full", "clause"]
    locked = lock(modes)
    out = {}
    for mode in modes:
        pool = teaching_pool(mode)
        parts = {k: features(k, mode) for k in ("pool", "val", "exam", "mail", "image")}
        summary, trials = compare(pool, parts)
        save(mode + "_trials.json", trials)
        methods = {}
        for teacher in ("default", "swapped", "reverse"):
            recipe = PROTOCOL["checkpoint"]
            history, log = train(
                pool, recipe["arm"], recipe["seed"], recipe["budget"], teacher
            )
            weights = state(pool, history)
            if teacher == "default":
                with np.load(ROOT / (mode + ".npz")) as z:
                    np.testing.assert_array_equal(z["model"], weights)
            methods[teacher] = {"rule": explain(weights), "log": log}
        metrics = {}
        ids = [r["i"] for r in locked[mode]["history"]]
        labels = np.array([r["y"] for r in locked[mode]["history"]])
        base = parts["pool"]["hidden"]
        center = base.astype("d").mean(0)
        for name, x in parts.items():
            b = x["bits"]
            keys = x["keys"]
            truth = x["truth"]
            sim = normalized(x["hidden"], center) @ normalized(base[ids], center).T
            met = {
                "concepts": (BITS[keys] == b).sum(0).tolist(),
                "keys": keys.tolist(),
                "direct": evaluate(truth, x["direct"]),
                "fixed": evaluate(truth, [target(u) for u in BITS[keys]]),
                "nearest": evaluate(truth, labels[sim.argmax(1)]),
            }
            for kind, model in methods.items():
                y = np.array([target(u, kind) for u in b])
                pred = np.array(model["rule"]["answers"])[keys]
                met[kind] = evaluate(y, pred)
            metrics[name] = met
        out[mode] = dict(**summary, methods=methods, metrics=metrics)
        print(mode, summary["primary"])
        for name, m in metrics.items():
            print(
                name,
                m["concepts"],
                [
                    m[t]["hits"]
                    for t in (
                        "direct",
                        "fixed",
                        "nearest",
                        "default",
                        "swapped",
                        "reverse",
                    )
                ],
            )
    save(
        "results19.json",
        {"signature": signature(), "selection": digest(locked), "data": out},
    )


if __name__ == "__main__":
    run()
