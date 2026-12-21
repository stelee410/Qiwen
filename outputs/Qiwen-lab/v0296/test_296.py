from pathlib import Path
import unittest
import numpy as np
from io292 import read, sha
from world import (
    World,
    warm,
    timeline,
    effect,
    DEC,
    LEX,
    listed,
    ETAS,
    SEEDS,
    decode,
    parse,
)
from gate import Writer, ARMS
from study296 import seal, simulate, summary, latency, regression, verdict
from follow296 import projection, disturb, reduce, ARMS2, CONDITIONS, measure
from active296 import trial, totals, pair
from restart import cold

F = Path("formal")


class Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = World()
        cls.events = timeline(29600)
        cls.obs = cls.w.observations(cls.events)
        cls.init = warm(cls.w.d, 29600, 1.2)

    def test_seals(self):
        self.assertEqual(seal(), read(F / "seal.json"))
        for name, directory in [
            ("formal/manifest.json", F),
            ("diagnostic/seal.json", Path(".")),
            ("active/seal.json", Path(".")),
        ]:
            for f, h in read(name).items():
                self.assertEqual(sha(directory / f), h)

    def test_hygiene(self):
        holdout = set(listed(LEX["probe"]))
        self.assertFalse(holdout.intersection(listed(LEX["practice"])))
        self.assertEqual(len(holdout), 20)
        self.assertTrue(all(parse(t)[0] == t for t in self.w.names))
        self.assertEqual(sum(self.w.conflict), 8)
        for seed in range(29600, 29900):
            events = timeline(seed)
            self.assertEqual(len(events), 240)
            self.assertFalse(holdout.intersection(e.message.text for e in events))
            self.assertEqual(len(set(e.message.source for e in events)), 219)
            for j in range(3):
                r = [e for e in events if e.phase == j and e.message.light == 2]
                self.assertEqual(sum(not e.clean for e in r), 8)
                b = [
                    e.message for e in r if e.kind in ("repeat", "correction", "stale")
                ]
                self.assertEqual(len(set(m.source for m in b)), 1)
                self.assertEqual([m.version for m in b], [1] * 6 + [2, 1])
                self.assertEqual(len(set(m.receipt for m in b)), 2)

    def test_teacher(self):
        for e, o in zip(self.events, self.obs, strict=True):
            m = e.message
            light = (0 if e.phase == 1 else 2) if m.light == 2 else m.light
            self.assertEqual(DEC[o[-1]] == effect(light, e.meaning), e.clean)
            self.assertEqual(
                set(vars(m)), {"source", "version", "text", "light", "receipt"}
            )
        for c in CONDITIONS:
            changed = disturb(self.events, c)
            for e, o in zip(changed, self.obs, strict=True):
                self.assertEqual(decode(e.message, self.w.model), o[-1])

    def test_receipts(self):
        writer = Writer("auto", self.init, 1.2)
        root = None
        for e, o in zip(self.events, self.obs, strict=True):
            before = writer.w.copy()
            reason, count, pred, prob = writer.observe(*o)
            if e.kind == "repeat":
                if root == e.message.source:
                    self.assertEqual(reason, "duplicate")
                root = e.message.source
            if e.kind == "stale":
                self.assertEqual(reason, "duplicate")
            if e.kind == "correction":
                self.assertEqual(writer.recent[e.message.source][0], 2)
            self.assertLessEqual(len(writer.recent), 64)
            if reason == "write":
                self.assertTrue(count >= 3 and prob < 0.85)
                i = 5 * (e.message.light + 1)
                before[i : i + 5] = writer.w[i : i + 5]
            np.testing.assert_array_equal(writer.w, before)

    def test_no_exam_in_updates(self):
        test = World()
        test.goal[:] = -1
        test.exam_x = np.zeros_like(test.exam_x)
        output = simulate(test, "auto", 1.2, self.init, self.events, self.obs)[0]
        np.testing.assert_array_equal(output, np.load(F / "weights_1.2.npz")["auto"][0])

    def test_fixed_trace(self):
        for arm in ARMS:
            state, result, trace = simulate(
                self.w, arm, 1.2, self.init, self.events, self.obs, True
            )
            self.assertEqual(trace, read(F / "trace.json")[arm])
            for k, v in result.items():
                self.assertEqual(v, read(F / "results_1.2.json")[arm][0][k])
            if arm == "auto":
                report, cases = self.w.scorer.apply(state, True)
                self.assertEqual(report, read(F / "report.json"))
                self.assertEqual(cases, read(F / "cases.json"))
                self.assertEqual(regression(cases), [])
                self.assertEqual(len(cases), 28)
                self.assertEqual(sum(len(c["rows"]) for c in cases.values()), 4032)

    def test_all_snapshots(self):
        metrics = read(F / "summary.json")
        for eta in ETAS:
            results = read(F / f"results_{eta}.json")
            with np.load(F / f"weights_{eta}.npz") as states:
                for a in ARMS:
                    self.assertEqual(summary(results[a]), metrics[str(eta)][a])
                    for row, w in zip(results[a], states[a], strict=True):
                        report, _ = self.w.scorer.apply(w)
                        p = [s["passed"] for s in report.values()]
                        for n in (22, 26, 28):
                            self.assertEqual(all(p[:n]), row["pass" + str(n)])
        self.assertEqual(verdict(metrics, read(F / "worse.json")), metrics["criteria"])

    def test_latency(self):
        self.assertEqual(latency([8, 7, 6, 7, 7, 8]), 6)
        self.assertEqual(latency([0] * 21 + [7] * 3), 24)
        self.assertEqual(latency([0] * 22 + [8] * 3), 25)
        self.assertEqual(latency([7, 7]), 25)

    def test_restart(self):
        wi = np.load(F / "weights_1.2.npz")["auto"][0]
        self.assertEqual(wi.nbytes, 800)
        with np.load("research.npz") as z:
            np.testing.assert_array_equal(wi, z["adapter"])
        self.assertEqual(sha("research.npz"), read("research.json")["sha"])
        self.assertFalse(read("research.json")["deployed"])
        np.testing.assert_array_equal(cold(), np.load("restart.npy"))
        np.testing.assert_array_equal(cold(), self.w.decisions(wi)[:, self.w.d.count :])

    def test_margin(self):
        rng = np.random.default_rng(15)
        for _ in range(100):
            a = rng.normal(size=5)
            for i in range(5):
                step = projection(a, i)
                b = a + step
                self.assertGreaterEqual(b[i] - max(np.delete(b, i)), 1.5 - 1e-10)
                self.assertAlmostEqual(step.sum(), 0)
                np.testing.assert_allclose(projection(b, i), 0, atol=1e-10)

    def test_diagnostics(self):
        data = read("diagnostic/summary.json")
        trace = read("diagnostic/trace.json")
        for eta in ETAS:
            rows = read(f"diagnostic/rows_{eta}.json")
            for c in CONDITIONS:
                e = disturb(timeline(29700), c)
                for a in ARMS2:
                    self.assertEqual(reduce(rows[c][a]), data[str(eta)][c][a])
                    r, t = measure(
                        self.w,
                        warm(self.w.d, 29700, eta),
                        eta,
                        a,
                        e,
                        self.w.observations(e),
                        True,
                    )
                    self.assertEqual(r, rows[c][a][0])
                    if eta == 1.2:
                        self.assertEqual(t, trace[c][a])

    def test_query_budget(self):
        for tag, stats in read("active/summary.json").items():
            e = disturb(
                timeline(29800), "root" if tag.startswith("root") else "independent"
            )
            rows = read(f"active/{tag}.json")
            self.assertEqual(pair(rows), stats["pair"])
            self.assertEqual(
                [v["wrong"] for v in rows["active"]],
                [v["wrong"] for v in rows["periodic"]],
            )
            for mode, series in rows.items():
                self.assertEqual(totals(series), stats[mode])
                r, t = trial(
                    self.w,
                    29800,
                    e,
                    self.w.observations(e),
                    warm(self.w.d, 29800, 1.2),
                    mode,
                    0.1 if tag.endswith(".1") else 0,
                    True,
                )
                self.assertEqual(r, series[0])
                self.assertEqual(t, read(f"active/{tag}_trace.json")[mode])
                for i in range(0, 120, 5):
                    self.assertEqual(
                        sum(z["query"] for z in t[i : i + 5]), int(mode != "passive")
                    )
                self.assertTrue(
                    all(
                        r["queries"] == (0 if mode == "passive" else 24) for r in series
                    )
                )


if __name__ == "__main__":
    unittest.main()
