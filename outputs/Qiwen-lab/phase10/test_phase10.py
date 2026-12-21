import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from confound19 import build
from console19 import Session
from data19 import get
from fresh19 import score, unseen
from learner19 import BITS, ERROR, RULES, belief, choose, posterior, reduction, state
from roles19 import parse
from runtime19 import approved, decide
from study19 import evaluate, gate, teaching_pool, train
from tasks19 import ROOT, digest, rows
from teacher19 import Oracle, target


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = teaching_pool("clause")

    def test_isolation(self):
        data = rows() + unseen()
        self.assertEqual(len({r["q"] for r in data}), 288)
        self.assertEqual(len(self.pool.text), 64)
        self.assertEqual(
            set(self.pool.text), {r["q"] for r in data if r.get("split") == "pool"}
        )
        oracle = Oracle()
        with self.assertRaises(ValueError):
            oracle.answer(64)
        oracle.answer(0)
        with self.assertRaises(ValueError):
            oracle.answer(0)
        for name in ["pool", "val", "exam", "mail", "image"]:
            part = get(name)[0]
            for i in range(0, len(part), 8):
                group = part[i : i + 8]
                self.assertEqual([r["bits"] for r in group], BITS.tolist())
                for k, r in enumerate(group):
                    for b in [4, 2, 1]:
                        self.assertEqual(
                            sum(
                                a != v
                                for a, v in zip(
                                    r["q"].split("。"), group[k ^ b]["q"].split("。")
                                )
                            ),
                            1,
                        )

    def test_expected_variance(self):
        p = posterior([(0, 0), (4, 1)])

        def var(q):
            v = belief(q)
            return (v * (1 - v)).sum()

        for k in range(8):
            expected = 0
            for y in (0, 1):
                q = p * np.where(RULES[:, k] == y, 1 - ERROR, ERROR)
                expected += q.sum() * var(q / q.sum())
            self.assertAlmostEqual(reduction(p)[k], var(p) - expected)

    def test_changes_with_feedback(self):
        for teacher in ("default", "swapped", "reverse"):
            hist, _ = train(self.pool, "active", 190, 16, teacher)
            a = state(self.pool, hist)
            np.testing.assert_array_equal(
                belief(a) > 0.5, [target(r, teacher) for r in BITS]
            )
            if teacher == "default":
                np.testing.assert_array_equal(a, approved())
            np.testing.assert_allclose(a, state(self.pool, list(reversed(hist))))

    def test_query_boundaries(self):
        h, l = train(self.pool, "active", 190, 64)
        self.assertEqual(len({i for i, y in h}), 64)
        self.assertEqual(len({r["cell"] for r in l[:8]}), 8)
        self.assertIsNone(choose(self.pool, h, list(range(64))))
        for history in [[(-1, 0)], [(4, 1), (4, 1)], [(64, 0)], [(1, 2)]]:
            with self.assertRaises(ValueError):
                state(self.pool, history)

    def test_counterfactual(self):
        pool, _old, new = build()
        self.assertGreater(len(new), 0)
        for r in new:
            self.assertEqual(r["q"].replace(r["insert"], "", 1), pool.text[r["parent"]])
        demo = json.loads((ROOT / "confound19.json").read_text())["worlds"]
        a, b = demo["default"], demo["swapped"]
        self.assertEqual(a[0]["question"], b[0]["question"])
        self.assertNotEqual(a[0]["feedback"], b[0]["feedback"])
        self.assertEqual(a[0]["rule"], b[0]["rule"])
        self.assertNotEqual(a[1]["rule"]["answers"], b[1]["rule"]["answers"])

    def test_roles(self):
        def f(t, s):
            return {
                "等我同意": [0, 0, 0, 5],
                "活动六点": [0, 8, 0, 0],
                "十点提醒": [8, 0, 0, 0],
            }[s]

        obs = parse("remind", "等我同意。活动六点。十点提醒。", f)
        self.assertEqual(obs["spans"], ["十点", "六点"])
        self.assertEqual(obs["key"], 7)
        with self.assertRaises(ValueError):
            parse("remind", "十点提醒。", f)

    def test_gate(self):
        y = [target(b) for b in BITS]
        perfect = evaluate(y, y)
        self.assertTrue(gate(perfect, perfect))
        self.assertFalse(gate(evaluate(y, [0] * 8), perfect))
        self.assertFalse(
            gate(evaluate(y, [target(b, "swapped") for b in BITS]), perfect)
        )

    def test_review(self):
        obs = {"key": 4, "assignment_gap": 4, "review_gap": 3}
        self.assertTrue(decide(approved(), obs, -3)["ask"])
        self.assertFalse(decide(approved(), obs, 3)["ask"])
        obs["key"] = 0
        self.assertFalse(decide(approved(), obs, -3)["ask"])
        r = json.loads((ROOT / "fresh19.json").read_text())
        self.assertEqual(r["summary"], score(unseen(), r["outputs"]))
        self.assertEqual(
            r["summary"]["questions"]
            + r["summary"]["escaped"]
            + r["summary"]["correct_without_query"],
            64,
        )

    def test_session(self):
        with TemporaryDirectory() as folder:
            s = Session(folder)
            self.assertIn("14:20", s.handle("因果实验"))
            p = s.policy()
            s.handle("直接")
            s.handle("撤销")
            np.testing.assert_array_equal(p, s.policy())
            s.handle("复原")
            s.handle("新课")
            s.handle("先问")
            s.handle("保存")
            file = next(Path(folder).glob("*.json"))
            p = s.policy()
            s.handle("复原")
            s.handle("读取 " + file.name)
            np.testing.assert_array_equal(p, s.policy())
            file.write_text("{}")
            s.handle("复原")
            self.assertIn("校验", s.handle("读取 " + file.name))
            self.assertIn("无效", s.handle("读取 ../abc.json"))

    def test_sources(self):
        m = json.loads((ROOT / "fresh_input.json").read_text())
        self.assertEqual(m["sha"], digest(approved().tolist()))
        self.assertEqual(m["guard"], digest((ROOT / "runtime19.py").read_text()))
        self.assertEqual(m["data"], unseen())
        self.assertEqual(rows(), json.loads((ROOT / "tasks.json").read_text()))
