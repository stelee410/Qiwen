"""Post-hoc exact identifiability in a discrete restriction of the recurrent network."""

from collections import Counter
from itertools import product
from pathlib import Path
import random
import numpy as np
from io292 import write, read
from identify import repeat, execute
from extension import answer
from worlds import teaching, build, TYPES
from network import fit, parse, prepare
from active import assess


def solutions(data):
    names = sorted({parse(s)[0] for w, _ in data for s in w["events"]})
    # Binary constraints only from terminal supervision, no operation labels.
    choices = list(product(range(3), repeat=2))
    edges = []
    for w, y in data:
        a, b = [parse(s)[0] for s in w["events"]]
        compatible = [
            (x, z)
            for x in choices
            for z in choices
            if (a != b or x == z) and execute({a: x, b: z}, w) == y
        ]
        edges.append((a, b, compatible))

    def search(domains):
        changed = True
        while changed:
            changed = False
            for a, b, valid in edges:
                remaining = [
                    (x, y) for x, y in valid if x in domains[a] and y in domains[b]
                ]
                if not remaining:
                    return []
                for t, subset in zip([a, b], map(set, zip(*remaining))):
                    if subset != domains[t]:
                        domains[t] = subset
                        changed = True
        if all(len(v) == 1 for v in domains.values()):
            return [{s: next(iter(v)) for s, v in domains.items()}]
        t = min(
            (k for k in names if len(domains[k]) > 1), key=lambda k: len(domains[k])
        )
        return [
            p for value in sorted(domains[t]) for p in search({**domains, t: {value}})
        ]

    return search({n: set(choices) for n in names})


def controls(root, archive):
    d = teaching()
    add = read(root / "discovery.json")["feedback"]
    original = solutions(d)
    final = solutions(d + add)
    for models, data in [(original, d), (final, d + add)]:
        assert all(all(execute(p, w) == y for w, y in data) for p in models)
    people = sorted(original[0])
    assert len(people) == 15
    with np.load(archive / "input.npz") as z:
        f = prepare(dict(z), d)
    draws = []
    for seed in range(292, 312):
        chosen = random.Random(seed).sample(people, len(add))
        data = d + [answer(repeat(t)) for t in chosen]
        w, _ = fit(data, f)
        metrics = {g: assess(*build(g), {"trial": (f, w)})[0]["trial"] for g in TYPES}
        draws.append(
            dict(
                seed=seed,
                selected=chosen,
                compatible=len(solutions(data)),
                metrics=metrics,
            )
        )
    return dict(before=original, after=final, random=draws)


if __name__ == "__main__":
    out = controls(Path("additional"), Path("archive"))
    write("controls.json", out)
    print(len(out["before"]), len(out["after"]))
    print(Counter(x["compatible"] for x in out["random"]))
    for g in TYPES:
        print(
            g,
            Counter(x["metrics"][g]["true"] for x in out["random"]),
            sum(x["metrics"][g]["passed"] for x in out["random"]),
        )
