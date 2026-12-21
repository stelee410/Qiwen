"""Fixed-budget active learning and independent matched validation."""

from pathlib import Path
from itertools import permutations
import random, sys, json
import numpy as np
from io292 import write, read, sha
from inventory import masked, listed, NEW
from simulation import PEOPLE, truth, assess, demonstration, packs
from run293 import inputs, setup, seal, targets, consistency
from align import train, features
from network import parse

EXTRA = read("final_material.json")
SOURCES = {t: k for lex in NEW.values() for t, k in listed(lex).items()}


def choose(scores, n=4):
    def gap(s):
        a, b = sorted(scores[s])[-2:]
        return b - a

    return sorted(scores, key=lambda s: (gap(s), s))[:n]


def feedback(sentences):
    rng = random.Random(293100)
    data = []
    for t in sentences:
        trials = []
        for op, tail in [
            ("A", "由{}接手保管，物主不变。"),
            ("B", "物主换成{}，实物不动。"),
        ]:
            a, b, c, d = rng.sample(["老" + p for p in PEOPLE], 4)
            y = truth([a, b], [(SOURCES[t], c, 0), (op, d, 0)])
            trials.append(
                dict(
                    people=[a, b, c, d],
                    events=[t.replace("小林", c), tail.format(d)],
                    final=y,
                )
            )
        data.append(dict(text=t, trials=trials))
    return data


def fresh_pack(n, lex):
    rng = random.Random(293200 + n)
    bank = []
    keys = []
    count = dict.fromkeys("ABCDE", 0)

    def pick(k):
        v = count[k] % 4
        count[k] += 1
        return v

    for i, item in enumerate(
        "编钟 砚滴 陶罐 木锤 画架 笛子 托盘 球拍 铜壶 沙漏 指南针 望远镜".split()
    ):
        names = rng.sample(["小" + p for p in PEOPLE], 6)
        start = names[:2]
        if n == 2:
            paths = []
            for j in range(2):
                ops = [
                    "AB",
                    "BE",
                    "DB",
                    "CA",
                    "AE",
                    "BA",
                    "DA",
                    "CB",
                    "EB",
                    "EA",
                    "AA",
                    "BB",
                ][(i + j * 5) % 12]
                paths.append(
                    [(k, names[2 + 2 * j + h], pick(k)) for h, k in enumerate(ops)]
                )
        else:
            op = ["BDBE", "AABC", "CAEB", "ACBD", "ABDE", "BBAE"][i % 6]
            steps = [(k, names[2 + j], pick(k)) for j, k in enumerate(op)]
            opts = [
                p
                for p in permutations(steps)
                if len(set(truth(start, p))) == 2
                and all(
                    len(set(truth(start, p[:j]))) == 2
                    for j, v in enumerate(p)
                    if v[0] == "D"
                )
            ]
            paths = rng.choice(
                [
                    (x, y)
                    for x in opts
                    for y in opts
                    if x[-1] == y[-1] and truth(start, x) != truth(start, y)
                ]
            )
        trips = rng.sample([0, 1], 2)
        for j, path in enumerate(paths):
            goal = truth(start, path)
            assert goal[0] != goal[1] and (not j or goal != keys[-1]["goal"])
            events = [lex[k][v].replace("{人}", p) for k, p, v in path]
            assert all(parse(s)[1] == p for s, (_, p, _) in zip(events, path))
            bank.append(
                dict(
                    start=start,
                    events=events,
                    item=item,
                    ctx=["甲乙丙丁"[i % 4], "一二三"[(i // 4 + trips[j]) % 3]],
                )
            )
            keys.append(dict(goal=goal, ops="".join(x[0] for x in path)))
    assert min(count.values()) >= 4
    return bank, keys


def load(cache, future):
    original = inputs(cache)
    path = future / "0.npz"
    assert read(future / "0.json")["sha"] == sha(path)
    with np.load(path) as z:
        new = sorted(t for lex in EXTRA.values() for t in listed(lex))
        assert (
            len(set(new)) == 40
            and set(new).isdisjoint(original["texts"])
            and list(z["texts"]) == new
        )
        return {k: np.concatenate([u, z[k]]) for k, u in original.items()}


def lock(formal, cache, future):
    return {
        **seal(cache),
        **{
            str(p): sha(p)
            for p in [
                Path(x) for x in ["follow.py", "follow.md", "final_material.json"]
            ]
            + list(formal.iterdir())
            + list(future.iterdir())
            if p.is_file()
        },
    }


def evaluate(out, formal, cache, future, refit):
    assert read(out / "seal.json") == lock(formal, cache, future)
    z = load(cache, future)
    texts = list(z["texts"].tolist())
    old, anchors, v = setup(inputs(cache))
    rows = demonstration()
    decoder = targets(rows, anchors)
    x0 = features(z, [texts.index(t) for t in sorted(r["text"] for r in rows)], "main")
    with np.load(formal / "main.npz") as m:
        scores = x0 @ m["w"]
        proto = m["proto"]
    pool = sorted(SOURCES)
    selected = choose({t: scores[texts.index(t)] for t in pool})
    samples = feedback(selected)
    if refit:
        learned, _ = train(z, rows + samples, anchors, "main")
        np.savez(out / "active.npz", **learned)
    with np.load(out / "active.npz") as m:
        assert np.array_equal(proto, m["proto"])
        x = features(
            z,
            [texts.index(t) for t in sorted(r["text"] for r in rows + samples)],
            "main",
        )
        after = x @ m["w"]

    def system(logits):
        return {t: proto[j] for t, j in zip(texts, logits.argmax(1), strict=True)}, v

    systems = dict(before=system(scores), active=system(after))
    more = {g + str(n): fresh_pack(n, lex) for g, lex in EXTRA.items() for n in [2, 4]}
    cases = {}
    reports = {}
    worse = []
    for g, (b, k) in {**packs(), **more}.items():
        reports[g], cases[g] = assess(b, k, systems)
        for r in cases[g]["rows"]:
            target = r["i"] if r["kind"] == "true" else None
            if r["out"]["before"] == target and r["out"]["active"] != target:
                worse.append(dict(group=g, i=r["i"], kind=r["kind"], out=r["out"]))
    evaluation = {k: listed(lex) for k, lex in EXTRA.items()}
    evaluation["selected"] = {t: SOURCES[t] for t in selected}
    evaluation["remaining"] = {t: SOURCES[t] for t in pool if t not in selected}
    sem = {
        g: {
            name: consistency(lex, p.argmax(1), decoder, a, p, texts)
            for name, p, a in [("before", scores, x0), ("active", after, x)]
        }
        for g, lex in evaluation.items()
    }
    randoms = []
    for i in range(2930, 2950):
        choices = random.Random(i).sample(pool, 4)
        m, r = train(z, rows + feedback(choices), anchors, "main")
        p = r @ m["w"]
        trial = {"random": system(p)}
        results = {g: assess(*pack, trial)[0]["random"] for g, pack in more.items()}
        trialhits = sum(
            decoder[p[texts.index(t)].argmax()] == k
            for g in EXTRA
            for t, k in evaluation[g].items()
        )
        randoms.append(dict(seed=i, samples=choices, summary=results, hit=trialhits))
    labels = {
        t: dict(
            before=decoder[scores[i].argmax()],
            active=decoder[after[i].argmax()],
            gap=round(float(np.diff(np.sort(scores[i])[-2:])[0]), 6),
            afterScores=after[i].round(6).tolist(),
        )
        for i, t in enumerate(texts)
    }
    return dict(
        summary=reports,
        cases=cases,
        random=randoms,
        labels=labels,
        feedback=samples,
        semantic=sem,
        worse=worse,
    )


def run(out, formal, cache, future):
    out.mkdir()
    write(out / "seal.json", lock(formal, cache, future))
    result = evaluate(out, formal, cache, future, True)
    for k, t in result.items():
        write(out / (k + ".json"), t)
    write(out / "manifest.json", {p.name: sha(p) for p in out.iterdir()})
    print([x["text"] for x in result["feedback"]])
    for g, d in result["summary"].items():
        print(
            g,
            *[
                tuple(
                    v[k]
                    for k in ("true", "reverse", "swapped", "one_wrong", "both_trips")
                )
                for v in d.values()
            ],
        )
    print("worse", len(result["worse"]))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
