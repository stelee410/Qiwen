import numpy as np
from pathlib import Path
import sys
from io292 import read, write, sha
from inventory import inventory, OLD, NEW, masked
from simulation import demonstration, packs, groups, assess
from active import combine
from network import unit
from align import train, classify, codebook, features

ARMS = (
    "main",
    "small",
    "single",
    "shuffle",
    "plain",
    "char",
    "hidden",
    "votes",
    "nearest",
    "direct",
)


def inputs(cache):
    parts = []
    for p in sorted(cache.glob("*.npz"), key=lambda t: int(t.stem)):
        assert sha(p) == read(p.with_suffix(".json"))["sha"]
        with np.load(p) as z:
            parts.append(dict(z))
    pooled = {k: np.concatenate([u[k] for u in parts]) for k in parts[0]}
    assert list(pooled["texts"]) == inventory()
    return pooled


def seal(cache):
    files = [
        Path(f)
        for f in [
            "plan.md",
            "inventory.py",
            "extractor.py",
            "align.py",
            "run293.py",
            "simulation.py",
            "tutorial.json",
            "holdout.json",
            "env.sh",
            "../v029/sense.py",
            "../phase3/stream_fit.py",
        ]
    ]
    files.extend(
        OLD / f
        for f in [
            "io292.py",
            "language.json",
            "unseen.json",
            "worlds.py",
            "network.py",
            "baseline.py",
            "study.py",
            "active.py",
            "additional/active.npy",
            "additional/details.json",
            "additional/summary.json",
            "additional/new.npz",
            "archive/input.npz",
            "additional/discovery.json",
        ]
    )
    return {str(p): sha(p) for p in files + sorted(cache.iterdir())}


def setup(z):
    old = combine(OLD / "archive", OLD / "additional")
    anchors = {
        t: old[t] for t in sorted(read(OLD / "additional/discovery.json")["after"])
    }
    idx = [list(z["texts"]).index(t) for t in anchors]
    with np.load(OLD / "archive/input.npz") as v:
        j = [list(v["texts"]).index(t) for t in anchors]
        parts = []
        for raw, reference in [
            (z["end"], v["end"]),
            (z["pool"][:, -1], v["pool"][:, -1]),
        ]:
            parts.append(
                unit(unit(raw.astype(float)) - unit(reference[j].astype(float)).mean(0))
            )
    old = {**dict(zip(z["texts"], unit(np.hstack(parts)))), **old}
    return old, anchors, np.load(OLD / "additional/active.npy")


def targets(rows, anchors):
    codes, ids, proto = codebook(rows, anchors)
    keys = groups()["anchors"]
    decoder = []
    for i in range(len(codes)):
        values = {keys[t] for t in anchors if ids[t] == i}
        assert len(values) == 1
        decoder.append(values.pop())
    assert len(set(decoder)) == len(decoder)
    return decoder


def consistency(lex, labels, decoder, X, H, texts):
    idx = np.array([texts.index(t) for t in lex])
    pred = labels[idx]
    y = np.array([decoder.index(v) for v in lex.values()])
    mask = np.triu(np.ones((len(y), len(y)), dtype=bool), 1)
    same = y[:, None] == y[None, :]
    match = (pred[:, None] == pred[None, :]) & (pred[:, None] >= 0)
    r = dict(n=len(y), hit=int((pred == y).sum()), used=len(set(pred) - {-1}))
    for k, m in [("same", mask & same), ("different", mask & ~same)]:
        r[k] = dict(total=int(m.sum()), merged=int(match[m].sum()))
        for name, matrix in [("before", X), ("after", H)]:
            a = unit(matrix[idx])
            r[k][name] = round(float((a @ a.T)[m].mean()), 6)
    return r


def minimal(guesses, decoder):
    lex = NEW["contrast"]
    pairs = (
        [("A", i, "E", i) for i in range(3)]
        + [("B", i, "C", i) for i in range(4)]
        + [("D", 0, "E", 3)]
    )
    out = []
    for k, i, m, j in pairs:
        a, b = masked(lex[k][i]), masked(lex[m][j])
        u, v = guesses[a], guesses[b]
        out.append(
            dict(
                a=a,
                b=b,
                truth=[k, m],
                guess=[u, v],
                different=u != v,
                correct=[u, v] == [k, m],
            )
        )
    return out


def evaluate(root, cache, refit):
    z = inputs(cache)
    rows = demonstration()
    legacy, anchors, v = setup(z)
    decoder = targets(rows, anchors)
    texts = list(z["texts"].tolist())
    systems = {"legacy": (legacy, v)}
    ids = {}
    metrics = {}
    projections = {}
    for a in ARMS:
        path = root / (a + ".npz")
        if refit:
            model, x = train(z, rows, anchors, a)
            np.savez(path, **model)
        else:
            keys = sorted(anchors if a == "small" else [r["text"] for r in rows])
            x = features(z, [texts.index(t) for t in keys], a)
        with np.load(path) as pack:
            model = dict(pack)
        label = classify(z, model, x, a, rows, anchors)
        ids[a] = label.tolist()
        projections[a] = x @ model["w"]
        systems[a] = (
            {t: model["proto"][j] for t, j in zip(texts, label, strict=True) if j >= 0},
            v,
        )
        for g, lex in groups().items():
            metrics.setdefault(g, {})[a] = consistency(
                lex, label, decoder, x, projections[a], texts
            )
    # Ground truth for the supervised upper bound and post-hoc interpretation only.
    semantics = {t: k for lex in groups().values() for t, k in lex.items()}
    proto = codebook(rows, anchors)[2]
    systems["oracle"] = ({t: proto[decoder.index(k)] for t, k in semantics.items()}, v)
    pred = {t: decoder[j] for t, j in zip(texts, ids["main"], strict=True)}
    labels = dict(
        texts=texts,
        ids=ids,
        decoder=decoder,
        truth=semantics,
        guess=pred,
        continuous=projections["main"].round(6).tolist(),
        minimal=minimal(pred, decoder),
    )
    report = {}
    cases = {}
    worse = []
    for g, (bank, keys) in packs().items():
        stats, d = assess(bank, keys, systems)
        report[g] = stats
        d["trace"] = [{k: t[k] for k in ["legacy", "main"]} for t in d["trace"]]
        cases[g] = d
        for r in d["rows"]:
            target = r["i"] if r["kind"] == "true" else None
            if r["out"]["legacy"] == target and r["out"]["main"] != target:
                worse.append(
                    dict(
                        group=g,
                        i=r["i"],
                        kind=r["kind"],
                        query=r["query"],
                        out=r["out"]["main"],
                    )
                )
    return dict(
        summary=report,
        cases=cases,
        semantic=metrics,
        labels=labels,
        worse=worse,
        training=rows,
    )


def run(root, cache):
    root.mkdir()
    lock = seal(cache)
    write(root / "seal.json", lock)
    results = evaluate(root, cache, True)
    for k, x in results.items():
        write(root / (k + ".json"), x)
    assert lock == seal(cache)
    write(root / "manifest.json", {p.name: sha(p) for p in root.iterdir()})
    for g, s in results["summary"].items():
        print(
            g,
            *(
                tuple(
                    s[a][k]
                    for k in ("true", "reverse", "swapped", "one_wrong", "both_trips")
                )
                for a in ("legacy", "main")
            ),
        )
    for g, t in results["semantic"].items():
        print(g, [m["hit"] for m in t.values()], t["main"])
    print("worse", len(results["worse"]))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
