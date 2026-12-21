import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from binding import Memory, compare, grammar
from measure import sha, read
from experiment import choose, grade, run_all, summarize
from datasets import historical, later
from run import prepare


class Learning(unittest.TestCase):
    def test_delta_and_restart(self):
        m = Memory()
        bank = [("甲", "一", "行为", f"agent{i}", f"target{i}") for i in range(24)]
        for i, r in enumerate(bank):
            m.write(i, r)
        self.assertEqual(m.w.nbytes, 131072)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            m.save(path)
            m = Memory.load(path)
            for i, r in enumerate(bank):
                self.assertEqual(m.reconstruct(i), r)
        original = m.w.copy()
        m.write(6, bank[6])
        np.testing.assert_array_equal(m.w, original)
        m.write(3, bank[10])
        m.write(8, None)
        for i in range(24):
            self.assertEqual(
                m.reconstruct(i), None if i == 8 else bank[10 if i == 3 else i]
            )
        m.w[:] = 0
        self.assertTrue(all(m.reconstruct(i) is None for i in range(24)))

    def test_untrusted(self):
        for source, seen in [
            ("cloud", ("甲", "二")),
            ("local", (None, "二")),
            ("local", ("甲", None)),
        ]:
            picks = choose(
                np.ones(24), np.arange(24), [("甲", "二")] * 24, seen, source
            )
            self.assertFalse(any(x is not None for x in picks.values()))

    def test_roles(self):
        from counter import refine

        def corrected(s):
            return refine(s, grammar(s))

        self.assertIsNone(grammar("译者被研究员感谢了。"))  # frozen parser gap
        a = grammar("研究员感谢了译者。")
        self.assertEqual(a, ("行为", "研究员", "译者"))
        self.assertEqual(compare(a, corrected("译者被研究员感谢了。")), "same")
        self.assertEqual(compare(a, corrected("研究员被译者感谢了。")), "reversed")
        self.assertEqual(compare(a, None), "unknown")

    def test_teaching(self):
        from education import fit, direction

        w = fit()
        a = ("行为", "宾客", "画师")
        p = direction(w, "画师得到了宾客的指导。", a)
        self.assertGreater(p, 0.45)
        self.assertEqual(p, -direction(w, "宾客得到了画师的指导。", a))
        self.assertIsNone(direction(w, "画师接受了指点。", a))

    def test_bar(self):
        def threshold(h, n):
            fake = []
            for i in range(24):
                for k, t, y in [
                    ("true", i, i if i < h else None),
                    ("reverse", None, i if i < n else None),
                    ("shared", i, None),
                    ("swapped", None, None),
                ]:
                    fake.append(dict(kind=k, target=t, out={"main": y}, group=None))
            return summarize(fake, "main", False)["passed"]

        self.assertTrue(threshold(20, 1))
        self.assertFalse(threshold(19, 1))
        self.assertFalse(threshold(24, 2))


class Results(unittest.TestCase):
    def check_run(self, groups, folder, old):
        rows = run_all(groups, folder, False, old)
        self.assertEqual(json.loads(json.dumps(rows)), read(folder / "rows.json"))
        report = grade(rows)
        self.assertEqual(report, read(folder / "summary.json"))
        for r in rows:
            self.assertEqual(r["out"]["main"], r["out"]["table"])
            if r["kind"] in ("partial", "empty", "external"):
                self.assertIsNone(r["out"]["main"])
            if r["out"]["main"] is not None:
                trace = r["trace"]["main"]
                self.assertNotIn(trace["relations"]["main"], ["reversed", "conflict"])
                self.assertGreaterEqual(trace["score"], 0.5)
        return report

    def test_leave_one_out(self):
        from omit_lesson import run

        result = run()
        self.assertEqual(result, read("omit_lesson.json"))
        self.assertEqual(result["omit_same"]["active"], 0)
        self.assertEqual(result["complete"], result["omit_next"])

    def test_additional(self):
        from education import grade_extra, source
        from counter import evaluate

        report, items = evaluate(Path("counter"), False)
        self.assertEqual(read("counter/summary.json"), report)
        self.assertEqual(json.loads(json.dumps(items)), read("counter/cases.json"))
        root = Path("transfer")
        self.check_run([later("transfer", root, source())], root, False)
        report, items = grade_extra(root)
        self.assertEqual(read(root / "education.json"), report)
        self.assertEqual(json.loads(json.dumps(items)), read(root / "decisions.json"))

    def test_last(self):
        from final_run import evaluate, materials

        root = Path("last")
        self.check_run([later("last", root, materials())], root, False)
        report, rows = evaluate(root)
        self.assertEqual(report, read(root / "final.json"))
        self.assertEqual(json.loads(json.dumps(rows)), read(root / "decisions.json"))
        self.assertEqual(len(rows), 3552)
        for row in rows:
            out = row["out"]
            self.assertEqual(out["combined"], None if row["rivals"] else out["lesson"])
            if row["kind"] in ("external", "empty", "partial"):
                self.assertIsNone(out["combined"])
        self.assertFalse(report["complex"]["main"]["passed"])
        self.assertFalse(report["last"]["lesson"]["passed"])
        self.assertFalse(report["last"]["conflict"]["passed"])
        self.assertFalse(report["last"]["inverted"]["passed"])
        self.assertTrue(all(a["combined"]["passed"] for a in report.values()))

    def test_old(self):
        report = self.check_run(historical(), Path("history"), True)
        for k, n in zip(
            ["first", "extra", "learned", "audit"], [24, 16, 24, 20], strict=True
        ):
            counts = report[k]["previous"]["counts"]
            self.assertEqual(counts["yes" if k == "first" else "true"]["hit"], n)
        self.assertEqual(report["audit"]["previous"]["counts"]["reverse"]["error"], 11)

    def test_new(self):
        root = Path("fresh")
        for f, h in read(root / "seal.json").items():
            self.assertEqual(sha(f), h)
        for f, h in read(root / "manifest.json").items():
            self.assertEqual(sha(root / f), h)
        for name, inputs in prepare().items():
            folder = root / name
            s = later(name, folder, inputs)
            self.assertEqual(len(s.cases), 96)
            for i in range(0, 96, 4):
                true, reverse, shared, swap = s.cases[i : i + 4]
                self.assertEqual(true.ctx, reverse.ctx)
                self.assertNotEqual(true.ctx, swap.ctx)
                self.assertEqual(true.q, swap.q)
                self.assertNotEqual(true.q, reverse.q)
            self.check_run([s], folder, False)


if __name__ == "__main__":
    unittest.main()
