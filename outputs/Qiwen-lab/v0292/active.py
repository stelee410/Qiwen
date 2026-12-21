import sys, subprocess, json, random
from collections import Counter
from pathlib import Path
import numpy as np
from identify import read_maps, request, cluster, repeat, candidates
from io292 import read, write, sha
from network import prepare, fit, predict, accepts, parse
from extension import NEW, additional, LEX, answer
from worlds import TYPES, build, teaching, probes
from baseline import locate
from study import grade, protocol


def seal(base, cache):
    return {
        **protocol(cache),
        **{
            f: sha(f)
            for f in [
                "active.py",
                "identify.py",
                "bridge.py",
                "extension.py",
                "supplement.md",
                "unseen.json",
            ]
        },
        **{str(p): sha(p) for p in base.iterdir() if p.is_file()},
    }


def learn(base, cache):
    d = teaching()
    with np.load(cache / "input.npz") as z:
        f = prepare(dict(z), d)
    with np.load(base / "weights.npz") as z:
        w = z["main"]
    original = read_maps(f, w, d)
    requests = request(original, d)
    extra = [answer(q["episode"]) for q in requests]
    w2, log = fit(d + extra, f)
    new = read_maps(f, w2, d)
    opts = candidates(new, d + extra)
    study = dict(
        requests=requests,
        feedback=extra,
        groups=cluster(new),
        loss=log,
        ambiguity_after=sum(len(x) > 1 for x in opts.values()),
        before=original,
        after=new,
    )
    return study, w, w2, f


def new_material(cache):
    with np.load(cache / "input.npz") as z:
        alltexts = set(z["texts"].tolist())
    new = sorted(t.replace("{人}", "小林") for lines in LEX.values() for t in lines)
    assert not alltexts.intersection(new) and len(set(new)) == 15
    return new


def run(root, base, cache):
    root.mkdir()
    write(root / "seal.json", seal(base, cache))
    study, w, w2, f = learn(base, cache)
    write(root / "discovery.json", study)
    np.save(root / "active.npy", w2)
    new = new_material(cache)
    subprocess.run(
        [sys.executable, "embed.py", str(root / "new.npz")],
        input=json.dumps(new),
        text=True,
        check=True,
    )
    probes = sorted((set(f) | set(new)) - set(study["after"]))
    with (root / "votes.jsonl").open("x") as file:
        subprocess.run(
            [sys.executable, "bridge.py"],
            input=json.dumps([study["groups"], probes]),
            text=True,
            check=True,
            stdout=file,
        )
    report, details, route = evaluate(root, base, cache)
    write(root / "summary.json", report)
    write(root / "details.json", details)
    write(root / "route.json", route)
    print(report.keys())
    for k, v in report.items():
        print(
            k,
            {
                a: [
                    c[s]
                    for s in ("true", "reverse", "swapped", "one_wrong", "both_trips")
                ]
                for a, c in v.items()
            },
        )
    write(root / "manifest.json", {f.name: sha(f) for f in root.iterdir()})


def combine(cache, root):
    assert sha(root / "new.npz") == read(root / "new.json")["sha"]
    with np.load(cache / "input.npz") as a, np.load(root / "new.npz") as b:
        return prepare(
            {k: np.concatenate([a[k], b[k]]) for k in ("texts", "end", "pool")},
            teaching(),
        )


def routes(f, groups, votes, offset=0):
    mapping = {t: f[t] for g in groups for t in g}
    route = {}
    assert set(votes) == set(f) - set(mapping)
    for text, rows in votes.items():
        assert len(rows) == 3
        i, n = Counter(r["pick"] for r in rows).most_common(1)[0]
        if n < 2 or i is None:
            route[text] = None
            continue
        j = (i + offset) % len(groups)
        route[text] = j
        mapping[text] = np.mean([f[t] for t in groups[j]], axis=0)
    return mapping, route


def assess(bank, keys, systems):
    states = [
        {
            a: predict(w, f, m) if all(parse(t)[0] in f for t in w["events"]) else None
            for a, (f, m) in systems.items()
        }
        for w in bank
    ]
    rows = []
    for i, kind, q in probes(bank, keys):
        j = locate(bank, q)
        out = {
            a: (
                j
                if j is not None and states[j][a] and accepts(states[j][a], q["people"])
                else None
            )
            for a in systems
        }
        rows.append(dict(i=i, kind=kind, query=q, out=out))
    return {a: grade(rows, a) for a in systems}, dict(
        bank=bank, keys=keys, trace=states, rows=rows
    )


def evaluate(root, base, cache):
    assert seal(base, cache) == read(root / "seal.json")
    f = combine(cache, root)
    votes = dict(map(json.loads, (root / "votes.jsonl").read_text().splitlines()))
    groups = read(root / "discovery.json")["groups"]
    bridge, route = routes(f, groups, votes)
    shifted, _ = routes(f, groups, votes, 1)
    with np.load(base / "weights.npz") as z:
        w = z["main"]
    v = np.load(root / "active.npy")
    systems = {
        "before": (f, w),
        "active": (f, v),
        "bridge": (bridge, v),
        "offset": (shifted, v),
    }
    report = {}
    details = {}
    for g in TYPES + NEW:
        b, k = build(g) if g in TYPES else additional(g)
        report[g], details[g] = assess(b, k, systems)
    return report, details, route


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
