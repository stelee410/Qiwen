"""Post-hoc intervention on the simulator, with the lexical observations fixed."""

from pathlib import Path
from itertools import permutations
import numpy as np
from io292 import read, write
from simulation import truth, demonstration, groups
from inventory import listed, TUTOR
from follow import load, EXTRA, SOURCES
from run293 import setup, inputs, targets
from align import train

OPS = "ABCDE"


def change(mapping):
    rows = demonstration()
    teach = listed(TUTOR)
    for r in rows:
        if r["text"] in teach:
            op = mapping[teach[r["text"]]]
            for t, tail in zip(r["trials"], "AB", strict=True):
                a, b, c, d = t["people"]
                t["final"] = truth([a, b], [(op, c, 0), (tail, d, 0)])
    return rows


def audit_changes():
    z = load(Path("cache"), Path("final_cache"))
    _, anchors, _ = setup(inputs(Path("cache")))
    dec = targets(demonstration(), anchors)
    original = read("followup/labels.json")
    prior = groups()["anchors"]
    items = dict(
        formal=SOURCES,
        final={s: k for lex in EXTRA.values() for s, k in listed(lex).items()},
    )
    records = []
    with np.load("formal/main.npz") as f:
        proto = f["proto"]
    for perm in permutations(OPS):
        if "".join(perm) != OPS and any(a == b for a, b in zip(OPS, perm)):
            continue
        mapping = dict(zip(OPS, perm))
        rows = change(mapping)
        m, x = train(z, rows, anchors, "main")
        np.testing.assert_array_equal(m["proto"], proto)
        choices = {
            s: dec[i] for s, i in zip(z["texts"], (x @ m["w"]).argmax(1), strict=True)
        }
        if "".join(perm) == OPS:
            assert rows == demonstration()
            assert choices == {t: r["before"] for t, r in original.items()}
            continue
        record = dict(
            effects="".join(perm),
            anchors=sum(choices[t] == k for t, k in prior.items()),
        )
        for name, lex in items.items():
            corrected = sum(choices[t] == mapping[k] for t, k in lex.items())
            kept = sum(choices[t] == k for t, k in lex.items())
            record[name] = dict(
                environment=corrected, literal=kept, other=len(lex) - corrected - kept
            )
        records.append(record)
    assert len(records) == 44

    def stats(v):
        return dict(total=sum(v), low=min(v), high=max(v))

    return dict(
        anchors=stats([r["anchors"] for r in records]),
        **{
            name: {k: stats([r[name][k] for r in records]) for k in records[0][name]}
            for name in items
        },
        worlds=records,
    )


if __name__ == "__main__":
    result = audit_changes()
    write("counter.json", result)
    print({k: v for k, v in result.items() if k != "worlds"})
