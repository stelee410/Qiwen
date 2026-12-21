from pathlib import Path
import unittest
import numpy as np
from run import Assessment, seal, summarize, contrast
from sleep import lesson, quiz, curriculum, SEEDS, ARMS, ETA
from io292 import read, sha
from environment import (
    Design,
    DEC,
    V4,
    contexts,
    listed,
    MATERIAL,
    truth,
    OPS,
    effect,
    parse,
    probes,
    locate,
    grade,
)
from protection import study, projector, adapt
from revise import audit
from restart import cold

F = Path("formal")


class SleepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Design()
        cls.scorer = Assessment(cls.d)

    def test_seals(self):
        self.assertEqual(seal(), read(F / "seal.json"))
        for k, v in read(F / "manifest.json").items():
            self.assertEqual(sha(F / k), v)
        for task in ["ledger", "diagnostic"]:
            for f, v in read(Path(task) / "seal.json").items():
                self.assertEqual(sha(f), v)

    def test_sources(self):
        self.assertEqual(len(self.d.names), 285)
        self.assertEqual(
            len(set(self.d.names) | set(listed(read("validation.json")))), 305
        )
        self.assertEqual(len(set(r["ticket"] for r in self.d.study)), 20)
        train = set(self.d.review[:, 0]) | set(self.d.old[:, :, :8, 0].flat)
        self.assertFalse(train & set(self.d.guard[:, 0]))
        self.assertFalse(train & set(self.d.exam[:, :, 0].flat))
        for i, s in enumerate(self.d.study):
            row, answer = self.d.generate(i, i)
            self.assertEqual(s["answer"], answer)
            self.assertNotEqual(row, s["obs"])
            self.assertEqual(set(row), {"text", "trials"})

    def test_balanced(self):
        for arm in ARMS:
            ws, r = lesson(self.d, arm, 29500, trace=True)
            self.assertEqual(r, read(F / (arm + "_log.json")))
            if arm == "none":
                self.assertEqual(r["updates"], 100)
                continue
            self.assertEqual((r["updates"], r["predictions"]), (140, 160))
            for n in (0, 4):
                pool = set(range(20))
                for b in r["blocks"][n : n + 4]:
                    if arm in ("sleep", "recall"):
                        self.assertEqual(
                            sorted([b["loss"][i] for i in pool], reverse=True)[:5],
                            [b["loss"][i] for i in b["selected"]],
                        )
                    self.assertTrue(pool.issuperset(b["selected"]))
                    pool.difference_update(b["selected"])
                self.assertFalse(pool)
            np.testing.assert_array_equal(ws["40"], np.load(F / f"{arm}_1.2.npy")[0])

    def test_replay_no_test_labels(self):
        d = Design()
        ref = lesson(d, "sleep", 29502)[0]["40"]
        d.exam[:] = -1
        d.guard[:] = -1
        np.testing.assert_array_equal(lesson(d, "sleep", 29502)[0]["40"], ref)

    def test_cold_restart(self):
        with np.load("cache/0.npz") as z:
            idx = [self.d.by[t] for t in z["texts"]]
        w = np.load(F / "sleep_1.2.npy")[0]
        self.assertEqual(w.nbytes, 800)
        np.testing.assert_array_equal(cold(), np.load("restart.npy"))
        np.testing.assert_array_equal(cold(), self.d.decisions(w)[:, idx])
        self.assertEqual(sha("research.npz"), read("research.json")["sha"])

    def test_formal_restart(self):
        w = np.load(F / "sleep_1.2.npy")[0]
        scores, cases = self.scorer.apply(w, True)
        self.assertEqual(scores, read(F / "report.json"))
        self.assertEqual(cases, read(F / "cases.json"))
        for g, old in read(V4 / "formal/cases.json").items():
            self.assertEqual(old["bank"], cases[g]["bank"])
            for x, y in zip(old["rows"], cases[g]["rows"], strict=True):
                self.assertEqual(x["query"], y["query"])
                self.assertEqual(x["out"]["learner"], y["out"]["sleep"])
        self.assertEqual(len(scores), 26)
        self.assertEqual(
            [k for k, s in scores.items() if not s["passed"]],
            ["daily_purple2", "daily_purple4"],
        )
        self.assertFalse(read("research.json")["deployed"])

    def test_curricula(self):
        for seed in SEEDS:
            initial, orders, mid, delay = curriculum(self.d, seed)
            for x in (initial, *orders):
                np.testing.assert_array_equal(np.sort(x), np.arange(20))
            self.assertEqual(mid.shape, delay.shape)
            self.assertFalse(set(mid[:, 0]) & set(self.d.guard[:, 0]))
            self.assertFalse(set(delay[:, 0]) & set(self.d.guard[:, 0]))

    def test_worlds(self):
        for g, j, b, k in contexts():
            if j == 2:
                lex = listed(MATERIAL[g.split("_")[0]])
                for i, w in enumerate(b):
                    steps = [
                        (effect(2, lex[parse(t)[0]]), parse(t)[1], 0)
                        for t in w["events"]
                    ]
                    self.assertEqual(truth(w["start"], steps), k[i]["goal"])
                    if len(steps) == 4:
                        self.assertEqual(
                            sorted(w["events"]), sorted(b[i ^ 1]["events"])
                        )
                        self.assertEqual(b[i ^ 1]["events"][-1], w["events"][-1])
            for i, p, q in probes(b, k):
                self.assertEqual(
                    locate(b, q),
                    None
                    if p in ("partial", "external")
                    else i ^ 1
                    if p == "swapped"
                    else i,
                )

    def test_bars(self):
        def passes(key, n, m):
            rows = [
                dict(
                    i=i,
                    kind=p,
                    out={
                        "s": i
                        if (i < n if p == "true" else (p == key and i < m))
                        else None
                    },
                )
                for i in range(24)
                for p in (
                    "true",
                    "swapped",
                    "one_wrong",
                    "reverse",
                    "partial",
                    "external",
                )
            ]
            return grade(rows, "s")["passed"]

        self.assertFalse(passes("reverse", 19, 0))
        for p in ("swapped", "one_wrong", "reverse"):
            self.assertTrue(passes(p, 20, 1))
            self.assertFalse(passes(p, 24, 2))
        for p in ("partial", "external"):
            self.assertFalse(passes(p, 24, 1))

    def test_every_snapshot(self):
        for eta in ("1.2", "0.4", "2.4"):
            results = read(F / f"results_{eta}.json")
            self.assertEqual(summarize(results), read(F / "summary.json")[eta])
            self.assertEqual(contrast(results), read(F / "pairs.json")[eta])
            for a in ARMS:
                for i, w in enumerate(np.load(F / f"{a}_{eta}.npy")):
                    z = results[a][i]
                    self.assertEqual(quiz(self.d, w), z["curve"]["40"])
                    self.assertEqual(
                        all(r["passed"] for r in self.scorer.apply(w)[0].values()),
                        z["pass26"],
                    )

    def test_protection(self):
        p = projector(self.d)
        np.testing.assert_allclose(p @ p, p, atol=1.0e-12)
        np.testing.assert_allclose(self.d.x[self.d.ids[2]] @ p, 0.0, atol=1.0e-12)
        self.assertEqual(study(), read("diagnostic/results.json"))

    def test_revisions(self):
        self.assertEqual(audit(), read("ledger/education.json"))
        r = read("ledger/retrieved.json")
        self.assertEqual(r["stats"]["sag"], [20, 0])
        self.assertEqual(sum(t["original"] != t["expected"] for t in r["rows"][:20]), 5)
        for t in r["rows"]:
            self.assertEqual(t["sag"], t["exact"])


if __name__ == "__main__":
    unittest.main()
