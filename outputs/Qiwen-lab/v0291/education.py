"""One labelled demonstration per construction. No test targets in fit or direction."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from measure import read, sha, write

from counter import refine
from datasets import historical, later, newer
from experiment import extract_roles, run_all, save, summarize
from run import FILES, prepare


def phi(kind, masked):
    text = "^" + masked.strip("。") + "$"
    a = np.zeros(8192)
    for width in (1, 2, 3, 4):
        for i in range(len(text) - width + 1):
            token = kind + "|" + text[i : i + width]
            j = int.from_bytes(
                hashlib.blake2s(token.encode(), digest_size=4).digest(), "little"
            )
            a[j % len(a)] += 1 if j >> 31 else -1
    return a / np.linalg.norm(a)


def fit():
    x = []
    y = []
    for item in Path("lessons.txt").read_text().splitlines():
        k, s, label = item.split("|")
        x.append(phi(k, s.replace("甲", "@").replace("乙", "@")))
        y.append(int(label))
    X = np.stack(x)
    return X.T @ np.linalg.solve(X @ X.T + 0.05 * np.eye(len(x)), np.array(y))


def direction(w, query, triple):
    if not triple or triple[0] == "方位":
        return None
    k, a, b = triple
    if a in b or b in a or query.count(a) != 1 or query.count(b) != 1:
        return None
    masked = query.replace(a, "@").replace(b, "@")
    p = float(phi(k, masked) @ w)
    return p if query.index(a) < query.index(b) else -p


def update(r, w):
    t = r["trace"]["main"]
    pred = r["out"]["main"]
    p = None
    if t:
        a = refine(t["record"], t["observed_role"])
        p = direction(w, r["query"], a)
    active = p is not None and abs(p) >= 0.45
    out = dict(main=pred, educated=pred, opposite=pred)
    if active:
        out["educated"] = r["out"]["plain"] if p > 0 else None
        out["opposite"] = r["out"]["plain"] if p < 0 else None
    return {**r, "out": out, "direction": p, "active": active}


def source():
    data = newer("transfer.txt", 29121)
    seen = {s for g in historical() for s in g.bank + g.queries}
    for b, q, _, _ in prepare().values():
        seen.update(b + q)
    assert set(data[0] + data[1]).isdisjoint(seen)
    return data


def train(out):
    out.mkdir()
    bank, qs, _, labels = source()
    np.save(out / "learner.npy", fit())
    write(
        out / "seal.json",
        {
            str(k): sha(k)
            for k in [
                *FILES,
                "counter.py",
                "education.py",
                "lessons.txt",
                "education.md",
                "transfer.txt",
                out / "learner.npy",
            ]
        },
    )
    subprocess.run(
        [sys.executable, "../v029/twin_train.py", str(out)],
        input=json.dumps([bank, labels, qs]),
        text=True,
        check=True,
    )
    extract_roles(out, set(bank + qs))
    rows = run_all([later("transfer", out, source())], out, True, False)
    save(rows, out)


def grade_extra(out):
    for f, d in read(out / "seal.json").items():
        assert sha(f) == d
    w = np.load(out / "learner.npy")
    np.testing.assert_allclose(w, fit())
    data = [
        update(r, w)
        for folder in [
            Path("history"),
            Path("fresh/everyday"),
            Path("fresh/complex"),
            out,
        ]
        for r in read(folder / "rows.json")
    ]
    report = {}
    for name in [
        "first",
        "extra",
        "learned",
        "audit",
        "everyday",
        "complex",
        "transfer",
    ]:
        rows = [r for r in data if r["dataset"].startswith(name)]
        report[name] = {
            k: summarize(rows, k, name == "first")
            for k in ["main", "educated", "opposite"]
        }
    return report, [r for r in data if r["active"] or r["dataset"] == "transfer"]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    train(root)
    summary, rows = grade_extra(root)
    write(root / "education.json", summary)
    write(root / "decisions.json", rows)
