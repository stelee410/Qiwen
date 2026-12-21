"""Two observable contexts and one persistent learner. Simulator and scoring separated."""

import random, sys
from pathlib import Path
from contextlib import chdir
import numpy as np
from io292 import read, write, sha
from plastic import Memory, ARMS
from network import predict, accepts, parse

OLD = Path("../v0293")
with chdir(OLD):
    from bundle import transform
    from follow import fresh_pack, load
    from inventory import listed, masked, TUTOR, SEEN
    from simulation import truth, probes, grade
    from baseline import locate
from align import signature

OPS = "ABCDE"
LIGHTS = ("蓝灯", "橙灯")
NEW = read("new.json")
META = read(OLD / "semantic.json")
DEC = read(OLD / "formal/labels.json")["decoder"]
HIST = OLD / "followup/cases.json"


def base():
    assert sha(OLD / "semantic.npz") == META["sha"]
    with np.load(OLD / "semantic.npz") as m:
        model = dict(m)
    with chdir(OLD):
        z = load(Path("cache"), Path("final_cache"))
    assert read("cache/0.json")["model"] == META["model"]
    assert sha("cache/0.npz") == read("cache/0.json")["sha"]
    with np.load("cache/0.npz") as f:
        assert set(f["texts"]) == set(listed(NEW)) and not set(z["texts"]) & set(
            f["texts"]
        )
        vectors = {}
        for group in [z, f]:
            scores = transform(group, model) @ model["w"]
            vectors.update(
                {
                    str(t): int(k)
                    for t, k in zip(group["texts"], scores.argmax(1), strict=True)
                }
            )
    return vectors, model


def effect(light, action):
    return ("ACBDE" if light else OPS)[OPS.index(action)]


def demo(text, action, seed):
    rng = random.Random(seed)
    trials = []
    for op in "AB":
        people = rng.sample(range(1000), 4)
        a, b, c, d = people
        trials.append(
            dict(people=people, final=truth([a, b], [(action, c, 0), (op, d, 0)]))
        )
    return dict(text=text, trials=trials)


def target(row, model):
    return model["codes"].tolist().index(list(signature(row)))


def lessons(v, model):
    # The update receives only a cue, the observed phrase's prediction and terminal feedback.
    words = {k: [masked(t) for t in TUTOR[k] + SEEN[k][:3]] for k in OPS}
    return {
        (k, i, a): (v[t], t, target(demo(t, a, 294000 + i), model))
        for k in OPS
        for i, t in enumerate(words[k])
        for a in OPS
    }


def schedule(pairs, style, seed=None):
    rng = random.Random(seed)
    order = {
        k: rng.sample(range(12), 12) if seed is not None else list(range(12))
        for k in OPS
    }
    for i in range(8):
        batch = []
        for k in OPS:
            for j in (0, 1):
                a = effect(j, k)
                if j and seed is not None and rng.random() < 0.2:
                    a = rng.choice(OPS.replace(a, ""))
                idx = order[k][i if style == "varied" else 0]
                batch.append((j, *pairs[k, idx, a]))
        yield batch


def train(pairs, arm, style="varied", seed=None):
    m = Memory(arm)
    for batch in schedule(pairs, style, seed):
        for obs in batch:
            m.learn(*obs)
        yield m


def diagnostic(m):
    choices = ["".join(DEC[m.read(j, DEC.index(k))] for k in OPS) for j in (0, 1)]
    return dict(
        blue=choices[0],
        orange=choices[1],
        old=sum(a == b for a, b in zip(choices[0], OPS)),
        changed=sum(choices[1][i] == effect(1, OPS[i]) for i in (1, 2)),
        full=sum(
            choices[j][i] == effect(j, k) for j in (0, 1) for i, k in enumerate(OPS)
        ),
    )


def courses(pairs, arm):
    result = {}
    for style in ["repeat", "varied"]:
        result[style] = [diagnostic(m) for m in train(pairs, arm, style)]
        noisy = []
        for seed in range(29400, 29500):
            m = next_end(train(pairs, arm, style, seed))
            noisy.append(diagnostic(m))
        result[style + "_noise"] = {
            k: sum(r[k] for r in noisy) for k in ("old", "changed", "full")
        }
        result[style + "_noise"]["perfect"] = sum(r["full"] == 10 for r in noisy)
    # After a clean eight-round course, isolate a duplicate error and a genuine rule change.
    for mode in ("echo", "shift"):
        m = next_end(train(pairs, arm))
        path = []
        for i in range(8):
            for k in "BC":
                idx = 8 if mode == "echo" else (8 + i) % 15
                m.learn(1, *pairs[k, idx, k])
            path.append(diagnostic(m))
        result[mode] = path
    return result


def next_end(gen):
    for m in gen:
        pass
    return m


def worlds():
    for g, r in read(HIST).items():
        yield g, 0, r["bank"], r["keys"]
    for n in (2, 4):
        for j in range(2):
            lex = {k: NEW[effect(j, k)] for k in OPS}  # the swap is its own inverse
            b, keys = fresh_pack(n, lex)
            yield ("blue", "orange")[j] + str(n), j, b, keys


def replay(bank, keys, light, mem, v, model):
    features = {t: model["proto"][mem.read(light, c)] for t, c in v.items()}
    traces = [predict(w, features, model["rule"]) for w in bank]
    rows = []
    for i, kind, q in probes(bank, keys):
        j = locate(bank, q)
        value = j if j is not None and accepts(traces[j], q["people"]) else None
        rows.append(dict(i=i, kind=kind, query=q, out={"learner": value}))
    return grade(rows, "learner"), dict(bank=bank, keys=keys, trace=traces, rows=rows)


def matched(mem, v):
    report = {}
    for mode in ("normal", "missing", "reversed"):
        hits = defer = wrong = 0
        rows = []
        for t, k in listed(NEW).items():
            for j in (0, 1):
                cue = {"normal": j, "missing": None, "reversed": 1 - j}[mode]
                code = mem.read(cue, v[t])
                guess = None if code is None else DEC[code]
                goal = effect(j, k)
                expected = (
                    None if mode == "missing" and effect(0, k) != effect(1, k) else goal
                )
                hits += guess == expected
                defer += guess is None
                wrong += guess is not None and guess != goal
                rows.append(
                    dict(text=t, light=j, guess=guess, goal=goal, expected=expected)
                )
        report[mode] = dict(ok=hits, defer=defer, wrong=wrong, rows=rows)
    return report


def run(out, refit):
    v, model = base()
    pairs = lessons(v, model)
    courses_by_arm = {arm: courses(pairs, arm) for arm in ARMS}
    trained = next_end(train(pairs, "distinct"))
    if refit:
        trained.save(out / "memory.npz")
    m = Memory.load(out / "memory.npz", weights_only=True)
    np.testing.assert_array_equal(trained.w, m.w)
    report, cases = {}, {}
    for g, j, b, k in worlds():
        report[g], cases[g] = replay(b, k, j, m, v, model)
    return dict(
        courses=courses_by_arm, matched=matched(m, v), report=report, cases=cases
    )


def seal():
    paths = [
        Path(x)
        for x in [
            "experiment.py",
            "plastic.py",
            "env.sh",
            "plan.md",
            "new.json",
            "cache/0.npz",
            "cache/0.json",
            "encode.sh",
            "../v0292/active.py",
            "../v0292/study.py",
            "../v0292/baseline.py",
            "../v0292/network.py",
            "../v0292/worlds.py",
            "../v0292/language.json",
        ]
    ]
    paths += list(OLD.glob("*.py")) + [
        HIST,
        OLD / "semantic.npz",
        OLD / "tutorial.json",
        OLD / "formal/labels.json",
    ]
    return {str(p): sha(p) for p in sorted(paths)}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    write(out / "seal.json", seal())
    results = run(out, True)
    assert seal() == read(out / "seal.json")
    for k, d in results.items():
        write(out / (k + ".json"), d)
    write(out / "manifest.json", {p.name: sha(p) for p in sorted(out.iterdir())})
    for g, d in results["report"].items():
        print(g, d["passed"], d["true"], d["reverse"], d["swapped"], d["one_wrong"])
    for k, d in results["matched"].items():
        print(k, d["ok"], d["defer"], d["wrong"])
    for k, d in results["courses"].items():
        print(
            k,
            *[
                "".join(str(r["changed"]) for r in d[c])
                for c in ("repeat", "varied", "echo", "shift")
            ],
            d["repeat_noise"],
            d["varied_noise"],
        )
