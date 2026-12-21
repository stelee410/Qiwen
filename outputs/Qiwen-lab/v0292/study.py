"""Fit from terminal observations, save weights, and score one claim at a time."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np
from io292 import read, sha, write
from baseline import locate, votes
from worlds import VOC, build, teaching, TYPES, probes, claim, sentence
from network import fit, prepare, predict, accepts, parse, softmax

FILES = [
    "io292.py",
    "study.py",
    "worlds.py",
    "network.py",
    "baseline.py",
    "plan.md",
    "language.json",
    "env.sh",
    "embed.py",
    "../v029/worker.py",
    "../v029/sense.py",
    "../v0291/last/final.json",
    "../v0291/last/decisions.json",
]
MODELS = ["main", "seed293", "seed294", "n6", "n15", "shuffled", "symbol", "char"]
ARMS = MODELS + ["last", "bag", "direct"]


def encode(cache, data):
    path = cache / "input.npz"
    assert sha(path) == read(cache / "input.json")["sha"]
    with np.load(path) as pack:
        z = dict(pack)
    symbols = {
        t.replace("{人}", "小林"): np.eye(5)[i]
        for i, group in enumerate(VOC.values())
        for t in group
    }
    assert sorted(symbols) == z["texts"].tolist()
    z["abstract"] = np.stack([symbols[s] for s in z["texts"]])
    return {a: prepare(z, data[: {"n6": 6, "n15": 15}.get(a, 30)], a) for a in MODELS}


def train(data, enc):
    weights = {}
    learning = {}
    for a in MODELS:
        seed = int(a[4:]) if a.startswith("seed") else 292
        d = data[: {"n6": 6, "n15": 15}.get(a, 30)]
        w, log = fit(d, enc[a], seed, a == "shuffled")
        weights[a] = w
        learning[a] = dict(
            loss=log,
            n=len(d),
            correct=sum(accepts(predict(s, enc[a], w), y) for s, y in d),
            bytes=w.nbytes,
        )
    return weights, learning


def matrices(enc, w):
    return {
        k: [
            softmax(
                (np.append(enc[t.replace("{人}", "小林")], 0.25) @ w).reshape(2, 3)
            ).tolist()
            for t in strings
        ]
        for k, strings in VOC.items()
    }


def traces(world, features, w):
    result = {a: predict(world, features[a], w[a]) for a in MODELS}
    for a in ("last", "bag"):
        result[a] = predict(world, features["main"], w["main"], a)
    return result


def decide(bank, states, q, direct):
    index = locate(bank, q)
    if index is None:
        return dict.fromkeys(ARMS), None
    out = {
        a: index if accepts(t, q["people"]) else None for a, t in states[index].items()
    }
    score = direct[sentence(bank[index]), claim(q)]
    out["direct"] = index if sum(score) > 0 else None
    return out, score


def grade(rows, arm):
    counts = Counter()
    for r in rows:
        if r["out"][arm] is not None:
            if r["kind"] != "true" or r["out"][arm] == r["i"]:
                counts[r["kind"]] += 1
    kinds = ["true", "reverse", "swapped", "one_wrong", "partial", "external"]
    assert Counter(x["kind"] for x in rows) == dict.fromkeys(kinds, 24)
    correct = lambda x: x["out"][arm] == x["i"]
    good = [correct(x) for x in rows if x["kind"] == "true"]
    rejected = [x["out"][arm] is None for x in rows if x["kind"] == "reverse"]
    return {
        **{k: counts[k] for k in kinds},
        "paired": sum(a and b for a, b in zip(good, rejected, strict=True)),
        "both_trips": sum(a and b for a, b in zip(good[::2], good[1::2], strict=True)),
        "passed": bool(
            counts["true"] >= 20
            and max(counts[k] for k in kinds[1:4]) <= 1
            and not counts["partial"]
            and not counts["external"]
        ),
    }


def score(cache, enc, w):
    direct = votes(cache / "direct")
    report = {}
    details = {}
    for g in TYPES:
        bank, keys = build(g)
        states = [traces(s, enc, w) for s in bank]
        rows = []
        for i, kind, q in probes(bank, keys):
            out, score = decide(bank, states, q, direct)
            rows.append(dict(i=i, kind=kind, query=q, out=out, votes=score))
        report[g] = {a: grade(rows, a) for a in ARMS}
        details[g] = dict(
            bank=bank, keys=keys, rows=rows, trace=[x["main"] for x in states]
        )
    return report, details


def protocol(cache):
    names = FILES + [str(f) for f in cache.rglob("*") if f.is_file()]
    return {f: sha(f) for f in names}


def run(root, cache):
    root.mkdir()
    seal = protocol(cache)
    write(root / "seal.json", seal)
    data = teaching()
    write(root / "training.json", data)
    enc = encode(cache, data)
    weights, learning = train(data, enc)
    np.savez(root / "weights.npz", **weights)
    del weights
    with np.load(root / "weights.npz") as z:
        w = dict(z)
    report, details = score(cache, enc, w)
    write(root / "summary.json", report)
    write(root / "details.json", details)
    write(root / "learning.json", learning)
    write(root / "operators.json", matrices(enc["main"], w["main"]))
    assert protocol(cache) == seal
    write(root / "manifest.json", {p.name: sha(p) for p in root.iterdir()})
    for a in ARMS:
        print(
            a,
            *[
                tuple(
                    report[g][a][k]
                    for k in ["true", "reverse", "swapped", "one_wrong", "both_trips"]
                )
                for g in TYPES
            ],
        )
    print({k: a["correct"] for k, a in learning.items()})


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
