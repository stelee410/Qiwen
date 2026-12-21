from pathlib import Path
import sys
import numpy as np
from io292 import read, sha, write
from environment import (
    Design,
    contexts,
    parse,
    predict,
    probes,
    locate,
    accepts,
    grade,
    DEC,
    V4,
    V3,
    listed,
    MATERIAL,
)
from sleep import SEEDS, ETA, ARMS, quiz, lesson, release_check


def seal():
    files = [
        Path(x)
        for x in [
            "plan.md",
            "material.json",
            "env.sh",
            "encode.sh",
            "cache/0.npz",
            "cache/0.json",
            "environment.py",
            "run.py",
            "sleep.py",
        ]
    ]
    for p in (V3, V4):
        files.extend(p.glob("*.py"))
    files += [
        V4 / "formal/memory.npz",
        V4 / "formal/cases.json",
        V3 / "semantic.npz",
        V3 / "tutorial.json",
        V3 / "formal/labels.json",
    ]
    for p in [Path("../v0292"), V3 / "cache", V3 / "final_cache", V4 / "cache"]:
        files.extend(p.glob("*.py" if p.name == "v0292" else "*.npz"))
    return {str(f): sha(f) for f in sorted(files)}


class Assessment:
    def __init__(self, d):
        self.d = d
        self.groups = {}
        self.memo = {}
        for g, j, b, k in contexts():
            texts = sorted({parse(s)[0] for r in b for s in r["events"]})
            pos = [d.by[t] for t in texts]
            qs = [(i, kind, q, locate(b, q)) for i, kind, q in probes(b, k)]
            self.groups[g] = j, b, k, texts, pos, qs

    def apply(self, w, record=False):
        choices = self.d.decisions(w)
        report = {}
        full = {}
        for g, (j, bank, keys, texts, pos, qs) in self.groups.items():
            codes = choices[j, pos]
            identity = (g, codes.tobytes())
            if record or identity not in self.memo:
                feat = {
                    t: self.d.model["proto"][code]
                    for t, code in zip(texts, codes, strict=True)
                }
                traces = [predict(b, feat, self.d.model["rule"]) for b in bank]
                rows = []
                for i, kind, q, ix in qs:
                    res = (
                        ix
                        if ix is not None and accepts(traces[ix], q["people"])
                        else None
                    )
                    rows.append(dict(i=i, kind=kind, query=q, out={"sleep": res}))
                metrics = grade(rows, "sleep")
                self.memo[identity] = metrics
                if record:
                    full[g] = dict(bank=bank, keys=keys, trace=traces, rows=rows)
            report[g] = self.memo[identity]
        return report, full


def summarize(results):
    stats = {}
    for a, rows in results.items():
        stats[a] = {}
        for k in rows[0]["curve"]:
            stats[a][k] = {
                p: sum(r["curve"][k][p] for r in rows)
                for p in ("changed", "same", "old")
            }
        for key in ["pass22", "pass4", "pass26", "safe"]:
            stats[a][key] = sum(r.get(key, 0) for r in rows)
    return stats


def contrast(r):
    report = {}
    for a, b in [
        ("sleep", "late"),
        ("recall", "spaced"),
        ("sleep", "recall"),
        ("sleep", "massed"),
        ("spaced", "massed"),
        ("sleep", "none"),
    ]:
        diff = np.array(
            [
                x["curve"]["40"]["changed"] - y["curve"]["40"]["changed"]
                for x, y in zip(r[a], r[b], strict=True)
            ]
        )
        report[a + "-" + b] = dict(
            pp=float(diff.mean() * 100 / 16),
            win=int((diff > 0).sum()),
            tie=int((diff == 0).sum()),
            loss=int((diff < 0).sum()),
            range=[int(diff.min()), int(diff.max())],
        )
    return report


def run(out):
    out.mkdir()
    lock = seal()
    write(out / "seal.json", lock)
    d = Design()
    scorer = Assessment(d)
    write(out / "records.json", d.study)
    allstats = {}
    allpairs = {}
    for eta in (ETA, 0.4, 2.4):
        result = {}
        for arm in ARMS:
            snapshots = []
            rows = []
            for seed in SEEDS:
                ws, log = lesson(d, arm, seed, eta, trace=seed == SEEDS.start)
                if seed == SEEDS.start and eta == ETA:
                    write(out / (arm + "_log.json"), log)
                row = dict(seed=seed, curve={k: quiz(d, w) for k, w in ws.items()})
                snapshots.append(ws["40"])
                rows.append(row)
            # Separate learning from the post-restart evaluation. Only 100 weights per seed.
            path = out / f"{arm}_{eta}.npy"
            np.save(path, np.stack(snapshots))
            del snapshots, ws
            saved = np.load(path, allow_pickle=False)
            for i, w in enumerate(saved):
                assert quiz(d, w) == rows[i]["curve"]["40"]
                stats, _ = scorer.apply(w)
                old = [s for g, s in stats.items() if "_purple" not in g]
                new = [s for g, s in stats.items() if "_purple" in g]
                assert len(old) == 22 and len(new) == 4
                pa, pb = all(s["passed"] for s in old), all(s["passed"] for s in new)
                rows[i].update(
                    pass22=pa, pass4=pb, pass26=pa and pb, safe=release_check(d, w) == 0
                )
            result[arm] = rows
        tag = str(eta)
        allstats[tag] = summarize(result)
        allpairs[tag] = contrast(result)
        write(out / f"results_{tag}.json", result)
        print(
            tag,
            [
                (a, s["40"], s["pass22"], s["pass4"], s["pass26"], s["safe"])
                for a, s in allstats[tag].items()
            ],
            flush=True,
        )
    write(out / "summary.json", allstats)
    write(out / "pairs.json", allpairs)
    w = np.load(out / f"sleep_{ETA}.npy")[0]
    report, cases = scorer.apply(w, True)
    old = read(V4 / "formal/cases.json")
    worse = []
    for g, case in old.items():
        for r, s in zip(case["rows"], cases[g]["rows"], strict=True):
            assert r["query"] == s["query"]
            right = r["i"] if r["kind"] == "true" else None
            if r["out"]["learner"] == right and s["out"]["sleep"] != right:
                worse.append(dict(group=g, i=r["i"], kind=r["kind"]))
    rows = []
    y = d.decisions(w)
    for style in ["daily", "contrast"]:
        for text, k in listed(MATERIAL[style]).items():
            rows.append(
                dict(
                    text=text,
                    style=style,
                    meaning=k,
                    base=DEC[d.base[d.idx(2, text)].argmax()],
                    guess=DEC[y[2, d.by[text]]],
                    goal="EBCDA"["ABCDE".index(k)],
                )
            )
    write(out / "exam.json", rows)
    write(out / "report.json", report)
    write(out / "cases.json", cases)
    write(out / "worse.json", worse)
    print(
        "fixed",
        sum(s["passed"] for s in report.values()),
        "worse",
        len(worse),
        "guard",
        release_check(d, w),
    )
    print(
        [
            (k, r["true"], r["reverse"], r["swapped"], r["one_wrong"])
            for k, r in report.items()
            if "_purple" in k or not r["passed"]
        ]
    )
    assert seal() == lock
    write(out / "manifest.json", {p.name: sha(p) for p in sorted(out.iterdir())})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
