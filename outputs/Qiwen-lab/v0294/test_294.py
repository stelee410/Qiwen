from pathlib import Path
from tempfile import TemporaryDirectory
import unittest, json
import numpy as np
from experiment import (
    base,
    read,
    sha,
    seal,
    run,
    HIST,
    NEW,
    listed,
    TUTOR,
    Memory,
    lessons,
    train,
    next_end,
    worlds,
    locate,
    probes,
    schedule,
    OPS,
    DEC,
    diagnostic,
    grade,
)
from gradient import run as gradient
from provenance import audit, observe
from join import combine

F = Path("formal")


class Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.model = base()
        cls.pairs = lessons(cls.v, cls.model)

    def test_seal(self):
        self.assertEqual(seal(), read(F / "seal.json"))
        for name, s in read(F / "manifest.json").items():
            self.assertEqual(sha(F / name), s)
        for name, s in read("neural/seal.json").items():
            self.assertEqual(sha(name), s)

    def test_split(self):
        self.assertFalse(set(listed(NEW)) & set(listed(TUTOR)))
        self.assertEqual(len(self.v), 225)
        self.assertEqual(len(listed(NEW)), 20)
        self.assertFalse(set(listed(NEW)) & {obs[1] for obs in self.pairs.values()})

    def test_budget(self):
        m = Memory()
        before = m.w.copy()
        for i in range(100):
            m.learn(1, 3, "same", 4)
        self.assertEqual(m.size[1, 3], 1)
        np.testing.assert_array_equal(m.w, before)
        m.learn(1, 3, "new", 4)
        self.assertEqual(m.read(1, 3), 3)
        m.learn(1, 3, "another", 4)
        self.assertEqual(m.read(1, 3), 4)
        self.assertIsNone(m.read(None, 3))
        for i in range(100):
            m.learn(1, 3, str(i), 3)
        self.assertEqual(m.read(1, 3), 3)
        self.assertEqual(m.size[1, 3], 8)
        self.assertEqual(m.pending.nbytes + m.w.nbytes + m.size.nbytes, 1130)

    def test_pairing(self):
        for seed in range(29400, 29500):
            a, b = [
                list(schedule(self.pairs, style, seed))
                for style in ["repeat", "varied"]
            ]
            self.assertEqual(a[0], b[0])
            for x, y in zip(a, b, strict=True):
                self.assertEqual([r[-1] for r in x], [r[-1] for r in y])
            self.assertEqual(len({r[2] for batch in b for r in batch}), 40)
            self.assertEqual(len({r[2] for batch in a for r in batch}), 5)

    def test_restart(self):
        mid = Memory()
        batches = list(schedule(self.pairs, "varied"))
        for obs in batches[0] + batches[1]:
            mid.learn(*obs)
        with TemporaryDirectory() as td:
            f = Path(td) / "checkpoint.npz"
            mid.save(f)
            resumed = Memory.load(f)
            cold = Memory.load(f, weights_only=True)
            for obs in batches[2]:
                resumed.learn(*obs)
                cold.learn(*obs)
            self.assertEqual(diagnostic(cold)["changed"], 0)
            self.assertEqual(diagnostic(resumed)["changed"], 2)
            for batch in batches[3:]:
                for obs in batch:
                    resumed.learn(*obs)
            deployed = Memory.load(F / "memory.npz", weights_only=True)
            np.testing.assert_array_equal(resumed.w, deployed.w)
            self.assertFalse(deployed.size.any())
            self.assertEqual(diagnostic(deployed)["full"], 10)

    def test_probes(self):
        for g, j, b, k in worlds():
            self.assertEqual(len(b), 24)
            for i, kind, q in probes(b, k):
                ix = locate(b, q)
                expected = (
                    None
                    if kind in ("external", "partial")
                    else i ^ 1
                    if kind == "swapped"
                    else i
                )
                self.assertEqual(ix, expected)
                if ix is not None:
                    self.assertEqual(k[ix]["goal"] == q["people"], kind == "true")
                if len(b[i]["events"]) == 4:
                    x, y = b[i]["events"], b[i ^ 1]["events"]
                    self.assertEqual(sorted(x), sorted(y))
                    self.assertEqual(x[-1], y[-1])

    def test_gate(self):
        def passes(n, key, bad):
            rows = [
                dict(
                    i=i,
                    kind=p,
                    out={
                        "learner": i
                        if (i < n if p == "true" else (key == p and i < bad))
                        else None
                    },
                )
                for i in range(24)
                for p in [
                    "true",
                    "reverse",
                    "swapped",
                    "one_wrong",
                    "external",
                    "partial",
                ]
            ]
            return grade(rows, "learner")["passed"]

        self.assertFalse(passes(19, "reverse", 0))
        for key in ["reverse", "swapped", "one_wrong"]:
            self.assertTrue(passes(20, key, 1))
            self.assertFalse(passes(24, key, 2))
        for key in ["external", "partial"]:
            self.assertFalse(passes(24, key, 1))

    def test_replay(self):
        d = run(F, False)
        for k, v in d.items():
            self.assertEqual(json.loads(json.dumps(v)), read(F / (k + ".json")))
        for g, case in read(HIST).items():
            x = d["cases"][g]
            for a, b in zip(case["rows"], x["rows"], strict=True):
                self.assertEqual(a["out"]["active"], b["out"]["learner"])
                self.assertEqual(a["query"], b["query"])
            for paths, tr in zip(case["trace"], x["trace"], strict=True):
                self.assertEqual(paths["active"], tr)
        self.assertEqual(len(d["report"]), 22)
        self.assertTrue(all(s["passed"] for s in d["report"].values()))

    def test_missing(self):
        d = read(F / "matched.json")
        self.assertEqual(d["missing"]["defer"], 16)
        for a, b in zip(d["normal"]["rows"], d["reversed"]["rows"], strict=True):
            self.assertEqual(a["text"], b["text"])
            self.assertEqual(a["goal"], b["goal"])
        self.assertEqual(d["reversed"]["wrong"], 16)

    def test_gradient(self):
        self.assertEqual(gradient(), read("neural/scores.json"))

    def test_evidence(self):
        d = combine()
        self.assertEqual(d, read("retrieval/join.json"))
        self.assertEqual(d["summary"]["sag2"], dict(correct=24, unsafe=0))
        self.assertEqual(d["summary"]["sag2"], d["summary"]["exact"])
        for row in read("retrieval/receipt.json")["rows"]:
            self.assertEqual(row["answers"]["sag2"], row["gold"])
            self.assertTrue(all("小林" not in s for s in row["hits"]["sag2"]))

    def test_provenance(self):
        self.assertEqual(audit(), read("provenance.json"))
        with self.assertRaises(ValueError):
            observe(Memory(), 1, 1, "", 1)


if __name__ == "__main__":
    unittest.main()
