from pathlib import Path
import sys
import numpy as np
from environment import (
    Design,
    listed,
    unit,
    transform,
    read,
    write,
    sha,
    check_file,
    softmax,
    fresh_pack,
    effect,
    OPS,
    DEC,
    MATERIAL,
    probes,
    locate,
    parse,
    masked,
)
from sleep import SEEDS, ETA, lesson, quiz, release_check, curriculum
from run import Assessment


def projector(d):
    inputs = d.x[d.review[:, 0]]
    return np.eye(20) - np.linalg.pinv(inputs, rcond=1.0e-10) @ inputs


def adapt(d, w, rows, p):
    w = w.copy()
    for idx, y in rows:
        diff = -softmax(d.base[idx] + d.x[idx] @ w)
        diff[y] += 1
        w += ETA * np.outer(p @ d.x[idx], diff)
    return w


def extra(d):
    lex = read("validation.json")
    f = Path("extra/0.npz")
    check_file(f)
    with np.load(f) as z:
        words = z["texts"].tolist()
        q = unit(transform(z, d.model) @ d.model["w"])
    assert len(words) == len(set(words)) == 20 and not set(words) & set(d.names)
    assert set(words) == set(listed(lex))
    x = np.zeros((20, 20))
    x[:, :5] = np.sqrt(0.6) * q
    x[:, 15:] = np.sqrt(0.4) * q
    prior = 2.0 * np.eye(5)[q.argmax(1)]
    labels = listed(lex)

    class Reader:
        model = d.model

        def decisions(self, w):
            return (prior + x @ w).argmax(1)[None]

    scorer = Assessment(d)
    scorer.groups.clear()
    scorer.d = Reader()
    for n in (2, 4):
        b, k = fresh_pack(n, {c: lex[effect(2, c)] for c in OPS})
        qs = [(i, kind, r, locate(b, r)) for i, kind, r in probes(b, k)]
        scorer.groups[str(n)] = 0, b, k, words, list(range(20)), qs

    def score(w):
        guess = scorer.d.decisions(w)[0]
        report, _ = scorer.apply(w)
        correct = {t: DEC[g] == effect(2, labels[t]) for t, g in zip(words, guess)}
        return dict(
            hit=sum(correct.values()),
            changed=sum(s for t, s in correct.items() if labels[t] in "AE"),
            passed=all(r["passed"] for r in report.values()),
            report=report,
        )

    return score


def oracle(d, w):
    # Scoring-only ceiling for the benefit of repairing upstream recognition.
    bad = []
    saved = d.decisions(w)
    for style in ("daily", "contrast"):
        for t, k in listed(MATERIAL[style]).items():
            i = d.idx(2, t)
            if DEC[d.base[i].argmax()] == k:
                continue
            rows = [d.idx(2, masked(s)) for s in MATERIAL["lesson"][k]]
            replacement = 2.0 * np.eye(5)[DEC.index(k)] + d.x[rows].mean(0) @ w
            saved[2, d.by[t]] = replacement.argmax()
            bad.append(t)

    class Reader:
        model = d.model

        def decisions(self, w):
            return saved

    reader = Assessment(d)
    reader.d = Reader()
    rep, _ = reader.apply(w)
    return dict(
        replaced=bad,
        passed=sum(s["passed"] for s in rep.values()),
        new={g: s for g, s in rep.items() if "_purple" in g},
    )


def study():
    d = Design()
    scorer = Assessment(d)
    fresh = extra(d)
    p = projector(d)
    identity = np.eye(20)
    rows = []
    fixed = {}
    reverse = d.review.copy()
    reverse[:, 1] = [DEC.index(k) for k in listed(MATERIAL["lesson"]).values()]
    prior = np.load("formal/sleep_1.2.npy")
    for pos, seed in enumerate(SEEDS):
        ready = lesson(d, "sleep", seed)[0]["ready"]
        delay = curriculum(d, seed)[-1]
        plain = adapt(d, ready, delay, identity)
        np.testing.assert_allclose(plain, prior[pos], atol=1.0e-12)
        shield = adapt(d, ready, delay, p)
        np.testing.assert_allclose(d.x[d.ids[2]] @ (shield - ready), 0, atol=1.0e-12)

        def measure(w):
            report, _ = scorer.apply(w)
            return dict(
                **quiz(d, w),
                guardLoss=release_check(d, w),
                pass22=all(
                    s["passed"] for g, s in report.items() if "_purple" not in g
                ),
                pass4=all(s["passed"] for g, s in report.items() if "_purple" in g),
                fresh=fresh(w),
            )

        def reversal(proj):
            w = adapt(d, shield, np.tile(reverse, (2, 1)), proj)
            ids = d.exam[2, :, 0]
            mask = d.exam[2, :, 2] == 1
            targets = d.exam[0, :, 1]
            return int(
                (((d.base[ids] + d.x[ids] @ w).argmax(1) == targets) & mask).sum()
            )

        rows.append(
            dict(
                seed=seed,
                ready=measure(ready),
                plain=measure(plain),
                shield=measure(shield),
                locked=reversal(p),
                unlocked=reversal(identity),
            )
        )
        if not pos:
            fixed = dict(plain=oracle(d, plain), shield=oracle(d, shield))
    summary = {}
    for arm in ["ready", "plain", "shield"]:
        stats = [r[arm] for r in rows]
        summary[arm] = {
            k: sum(r[k] for r in stats) for k in ("changed", "old", "pass22", "pass4")
        }
        summary[arm]["guardPassed"] = sum(not r["guardLoss"] for r in stats)
        summary[arm]["fresh"] = {
            k: sum(r["fresh"][k] for r in stats) for k in ("hit", "changed", "passed")
        }
    for k in ["locked", "unlocked"]:
        summary[k] = sum(r[k] for r in rows)
    return dict(
        rank=int(np.linalg.matrix_rank(identity - p)),
        summary=summary,
        fixed=fixed,
        rows=rows,
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    write(
        out / "seal.json",
        {
            p: sha(p)
            for p in [
                "protection.md",
                "protection.py",
                "validation.json",
                "extra/0.npz",
                "formal/manifest.json",
            ]
        },
    )
    r = study()
    write(out / "results.json", r)
    print(r["summary"], r["fixed"], r["rows"][0])
