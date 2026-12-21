"""Post-hoc analysis of archived 35B scores. No inference, retraining or test-time label access."""

import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / "night"
WORK = SRC.parents[2] / "work/night"


def read(name):
    return json.loads((SRC / name).read_text())


def margin(scores):
    no, yes = np.array(scores, dtype=float).T
    return yes - no


def check(row, panel):
    m = margin(row["scores"])
    assert (m > 0).astype(int).tolist() == row["pred"]
    assert sum((m > 0) == labels(panel)) == row["hits"]
    return m


def labels(panel):
    return np.array([r["y"] for r in panel])


def measures(panel, m):
    y = labels(panel)
    assert len(y) == len(m)
    assert all(
        a["question"] == b["question"] and a["y"] != b["y"]
        for a, b in zip(panel[::2], panel[1::2], strict=True)
    )
    correct = (m > 0) == y
    gap = (m[::2] - m[1::2]) * (2 * y[::2] - 1)
    return {
        "hits": int(correct.sum()),
        "both": int(correct.reshape(-1, 2).all(1).sum()),
        "rank_win": int((gap > 0).sum()),
        "ties": int((gap == 0).sum()),
        "rank_points": float((gap > 0).sum() + 0.5 * (gap == 0).sum()),
        "yes": int((m > 0).sum()),
    }


def threshold(x, y):
    # Equivalent splits grouped by equal logit margin. Include 0 and the all-positive prediction.
    choices = np.unique(np.r_[0.0, x, np.nextafter(x.min(), -np.inf)])
    return min(choices, key=lambda t: (np.count_nonzero((x > t) != y), abs(t), t))


def compare():
    panels = {
        "blind": read("blind.json"),
        "guard": read("../phase13/items.json")["guard"],
    }
    train = read("stream.json")
    parts = []
    for i, h in enumerate(read("signals.json")["hashes"]):
        p = WORK / f"signal{i:02}.npz"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h
        with np.load(p) as z:
            parts.append(margin(z["pair"]))
    x = np.concatenate(parts)
    assert len(x) == len(train)
    records = []
    for s in range(31, 94):
        idx = read(f"fit35-{s}.json")["indices"]
        assert len(idx) == len(set(idx)) == 128
        t = threshold(x[idx], labels(train)[idx])
        r = read(f"eval35-{s}.json")["results"]
        q = panels["blind"]
        g = panels["guard"]
        orig = check(r["base"]["blind"], q)
        old = check(r["base"]["guard"], g)
        keep = (old > 0) == labels(g)
        for method, m, guard in [
            ("factory", orig, old),
            ("threshold", orig - t, old - t),
            (
                "experts",
                check(r["trained"]["blind"], q),
                check(r["trained"]["guard"], g),
            ),
        ]:
            records.append(
                dict(
                    seed=s,
                    method=method,
                    threshold=float(t) if method == "threshold" else 0,
                    **measures(q, m),
                    old_lost_pct=100 * float(np.mean(((guard > 0) != labels(g))[keep])),
                )
            )
    return records


def breakdown():
    panel = read("blind.json")
    groups = {}
    for g in range(4):
        ids = [i for i, row in enumerate(panel) if row["group"] == g]
        assert len(ids) == 16
        diffs = []
        for s in range(31, 94):
            r = read(f"eval35-{s}.json")["results"]
            a, b = [
                measures([panel[i] for i in ids], check(r[k]["blind"], panel)[ids])
                for k in ("base", "trained")
            ]
            diffs.append([b[k] - a[k] for k in ("hits", "rank_points")])
        groups[g] = dict(
            zip(
                ("hits_delta", "rank_points_delta"),
                np.mean(diffs, axis=0).tolist(),
                strict=True,
            )
        )
    return groups


def longrun():
    panel = read("drift_panel.json")
    results = []
    for label, name in [
        ("factory", "drift_ref.json"),
        ("711", "drift-711-same-10.json"),
        ("912", "drift-912-same-10.json"),
    ]:
        r = read(name)["results"]
        for kind, p in panel.items():
            results.append(
                dict(run=label, phrasing=kind, **measures(p, check(r[kind], p)))
            )
    return results


if __name__ == "__main__":
    raw = compare()
    table = {}
    for arm in ("factory", "threshold", "experts"):
        rows = [r for r in raw if r["method"] == arm]
        table[arm] = {
            k: round(float(np.mean([r[k] for r in rows])), 3)
            for k in rows[0]
            if k not in ("seed", "method")
        }
    groups = breakdown()
    assert np.isclose(
        sum(g["rank_points_delta"] for g in groups.values()),
        table["experts"]["rank_points"] - table["factory"]["rank_points"],
        atol=0.00051,
    )
    result = {"means": table, "group_deltas": groups, "longrun": longrun(), "raw": raw}
    print(table, result["longrun"], sep="\n")
    (OUT / "recheck.json").write_text(json.dumps(result, indent=2) + "\n")
