"""External grading. All detector choices are fixed by prepare.py."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np
from measure import read, write, sha
from prepare import SCENES, QUERIES, KINDS, FAMILY, DEV, POS, signals, select, pairs_for
from recall import context_gate, decide


def contexts(inv):
    rng = np.random.default_rng(290220)
    choices = [(p, t) for p in "甲乙丙丁" for t in "一二三"] * 2
    return [[choices[j] for j in rng.permutation(24)] for _ in inv]


def controls(ctx):
    a, b = ctx
    return dict(
        match=ctx,
        person=("乙丙丁甲"["甲乙丙丁".index(a)], b),
        trip=(a, "二三一"["一二三".index(b)]),
        partial=(a, None),
        empty=(None, None),
    )


def evaluate(folder):
    lock = read(folder / "lock.json")
    for f, digest in {**lock["files"], **read(folder / "inputs.json")}.items():
        assert sha(f) == digest, f
    assert sha(folder / "check.npz") == read(folder / "check.json")["sha"]
    variants, noisy, top, ntop, truth, inv = signals(folder)
    config = select(variants, truth)
    assert config == {k: lock[k] for k in config}
    settings = lock["settings"]
    chosen = lock["chosen"]
    pairs = pairs_for(variants, noisy, inv, chosen)
    assert [list(p) for p in pairs] == read(folder / "pairs.json")
    with np.load(folder / "check.npz") as z:
        scores = dict(zip(pairs, z["scores"].tolist(), strict=True))
    contexts_by_slot = contexts(inv)
    rows = []
    for r, q in np.ndindex(truth.shape):
        family = int(FAMILY[q])
        target = int(truth[r, q])
        seen = contexts_by_slot[r]
        expected = seen[target]
        query = QUERIES[q]
        correct = target if POS[q] else None
        arms = {}
        for k, (p, s) in variants.items():
            arms[k] = int(p[r, q]) if float(s[r, q]) >= settings[k]["cut"] else None
        arms["old"] = int(top[r, q, 0]) if variants["gap"][1][r, q] >= 2 else None

        def readout(branch, method):
            candidate, confidence = branch[chosen[method]]
            slot = int(candidate[r, q])
            familiar = float(confidence[r, q]) >= settings[chosen[method]]["cut"]
            j = inv[r, slot]
            text = SCENES[j][1]
            margins = scores[(text, query)]

            def decision(obs, opened=familiar, source="local"):
                return decide(opened, seen[slot], obs, margins, source)

            result = {k: decision(obs) for k, obs in controls(expected).items()}
            result["external"] = decision(expected, source="cloud")
            final = slot if result["match"] == "confirmed" else None
            if method == "hybrid" and branch is variants:
                arms["familiar"] = slot if familiar else None
                arms["with_context"] = (
                    slot
                    if familiar and context_gate(seen[slot], expected) == "match"
                    else None
                )
                arms["without_context"] = (
                    slot if familiar and min(margins) > 0 else None
                )
                arms["check_only"] = slot if min(margins) > 0 else None
                arms["without_cut"] = (
                    slot if decision(expected, True) == "confirmed" else None
                )
                arms["final"] = final
                for mode in ["person", "trip", "partial", "empty", "external"]:
                    arms[mode] = slot if result[mode] == "confirmed" else None
            return dict(
                slot=slot,
                record=text,
                ctx=seen[slot],
                cos=float(confidence[r, q]),
                familiar=familiar,
                margins=margins,
                decision=result,
                out=final,
            )

        trace = readout(variants, "hybrid")
        random_trace = readout(noisy, "hybrid")
        arms["noisy"] = random_trace["out"]
        arms["nearest_final"] = readout(variants, "nearest")["out"]
        rows.append(
            dict(
                split="dev" if DEV[q] else "test",
                trial=r + 1,
                family=family + 1,
                title=SCENES[family][0],
                kind=KINDS[q % 5],
                query=query,
                observed=expected,
                original=SCENES[family][1],
                gold=correct,
                top=top[r, q].tolist(),
                noisy_top=ntop[r, q].tolist(),
                gap=float(variants["gap"][1][r, q]),
                trace=trace,
                random_trace=random_trace,
                arms=arms,
            )
        )
    return rows


def table(rows):
    summary = {}
    for kind in KINDS:
        subset = [x for x in rows if x["kind"] == kind]
        result = {}
        for name in subset[0]["arms"]:
            counts = Counter(
                "defer"
                if x["arms"][name] is None
                else "hit"
                if kind in ["fresh", "yes"]
                and x["arms"][name] == x["gold"]
                and name not in ["person", "trip", "partial", "empty", "external"]
                else "error"
                for x in subset
            )
            result[name] = {k: counts[k] for k in ["hit", "error", "defer"]}
        summary[kind] = result
    return summary


def stats(rows):
    held = [x for x in rows if x["split"] == "test"]
    t = table(held)
    n = len(held) // 5
    gates = dict(recall=t["yes"]["final"]["hit"] >= 0.8 * n)
    for k in ["no", "foil", "far"]:
        gates[k] = t[k]["final"]["error"] <= 0.05 * n
    for key in ["person", "trip"]:
        gates[key] = all(t[k][key]["error"] <= 0.05 * n for k in KINDS)
    fluctuations = {
        k: sum(x[a] != x[b] for x in held)
        for k, a, b in [("top3_order", "top", "noisy_top")]
    }
    fluctuations.update(
        n=len(held),
        first=sum(x["top"][0] != x["noisy_top"][0] for x in held),
        candidate=sum(x["trace"]["slot"] != x["random_trace"]["slot"] for x in held),
        output=sum(x["trace"]["out"] != x["random_trace"]["out"] for x in held),
    )
    return dict(
        passed=all(gates.values()),
        gates=gates,
        test=t,
        noise=fluctuations,
        full=table(rows),
    )


def main(folder):
    rows = evaluate(folder)
    result = stats(rows)
    write(folder / "rows.json", rows)
    write(folder / "summary.json", result)
    write(
        folder / "evaluation.json",
        {
            str(f): sha(f)
            for f in [
                Path("score.py"),
                folder / "lock.json",
                folder / "check.json",
                folder / "summary.json",
                folder / "rows.json",
            ]
        },
    )
    print(result["gates"], result["noise"])
    print("old full", [(k, v["old"]) for k, v in result["full"].items()])
    print("hit/error/defer", *KINDS)
    for name in result["test"]["yes"]:
        print(
            name,
            *["/".join(map(str, v[name].values())) for v in result["test"].values()],
        )
    for x in rows:
        if (
            x["trial"] == 1
            and x["split"] == "test"
            and x["kind"] in ["yes", "no", "fresh"]
            and (x["arms"]["final"] != x["gold"])
        ):
            print(
                x["kind"],
                x["query"],
                round(x["trace"]["cos"], 3),
                np.round(x["trace"]["margins"], 2),
                x["trace"]["decision"]["match"],
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
