import unittest

import numpy as np

from benchmark import gate
from hierarchy import concepts, describe, dump, fit, induce, restore
from syllabus import syllabus


class Test(unittest.TestCase):
    def test_split(self):
        rows = syllabus()
        self.assertEqual(len({r["q"] for r in rows}), 400)
        self.assertTrue(all(r["split"] == "feedback" for r in rows[:96]))
        self.assertTrue(all(r["split"] != "feedback" for r in rows[96:]))

    def test_selection(self):
        keys = [0, 1, 2, 3] * 8
        for kind, target in [
            ("constant", [1] * 4),
            ("scene", [1, 1, 0, 0]),
            ("time", [0, 1, 0, 1]),
            ("interaction", [1, 0, 0, 1]),
        ]:
            result = induce(keys, target * 8)
            self.assertEqual(kind, result["kind"])
            self.assertEqual(
                [int(np.argmax(result["counts"][leaf])) for leaf in result["mapping"]],
                target,
            )

    def test_weak(self):
        m = fit([(1, 1, {}), (1, 0, {})])
        self.assertFalse(describe(restore(dump(m)), 1)["learned"])
        self.assertEqual(int(concepts([[0, 1], [5, 2]])), 2)
        with self.assertRaises(ValueError):
            concepts([[np.nan, 4], [2, 1]])

    def test_regression(self):
        def v(k):
            return {"hits": k, "ok": [True] * k + [False] * (32 - k)}

        a = {"old_val": v(30), "new_val": v(24)}
        self.assertFalse(gate(a, a))
        self.assertTrue(gate(a, {"old_val": v(30), "new_val": v(28)}))
        self.assertFalse(gate(a, {"old_val": v(29), "new_val": v(30)}))

    def test_boundary(self):
        from consolidate import boundary, classify

        x = np.array([[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        raw = np.array([2, 3, 0, 1])
        np.testing.assert_array_equal(
            classify(boundary(x, [0, 0, 1, 1]), x, raw), [0, 1, 2, 3]
        )
        self.assertIsNone(boundary(x, [0] * 4))
        np.testing.assert_array_equal(classify(None, x, raw), raw)
        with self.assertRaises(ValueError):
            boundary(x, [0, 1, 2, 1])

    def test_snapshot(self):
        from consolidate import approved, decode, encode

        model = approved()
        clone = decode(encode(model))
        np.testing.assert_equal(clone[0], model[0])
        self.assertEqual(dump(clone[1]), dump(model[1]))
        with self.assertRaises(ValueError):
            decode(encode(((np.zeros(2), np.zeros(3)), model[1])))

    def test_challenge(self):
        from challenge import challenge
        from clock_lesson import course

        all_rows = syllabus() + challenge() + course()
        self.assertEqual(len({r["q"] for r in all_rows}), 504)
        for i in range(0, 48, 4):
            group = challenge()[i : i + 4]
            self.assertEqual([r["domain"] for r in group], list("AABB"))
            self.assertEqual([r["timed"] for r in group], [False, True] * 2)
            self.assertEqual(
                [r["want"] for r in group],
                ["add_task", "add_event", "add_event", "add_task"],
            )
        val = [r for r in course() if r["split"] == "val"]
        for r in val:
            self.assertEqual(
                r["domain"], "B" if "外婆" in r["q"] or "姐姐" in r["q"] else "A"
            )

    def test_session(self):
        from challenge import challenge
        from clock_lesson import course
        from console9 import Session, answer

        s = Session(None)
        self.assertIn("已验证", s.show())
        self.assertIn("暂无", s.handle("新课"))
        for r in [challenge()[0], course()[-1]]:
            self.assertIn("测评集", s.handle("教 工作 待办 " + r["q"]))
        self.assertIn("已验证", s.handle("复原"))
        self.assertIn("暂缓", answer([6536, 11836]))

    def test_protection(self):
        from types import SimpleNamespace

        from benchmark import Study

        with self.assertRaises(ValueError):
            Study.example(SimpleNamespace(pool=range(96)), 96)
        old = {"hits": 3, "ok": [True, True, True, False, False]}
        changed = {"hits": 3, "ok": [False, False, True, True, True]}
        self.assertFalse(
            gate(
                {"old_val": old, "new_val": old},
                {"old_val": changed, "new_val": {"hits": 4}},
            )
        )
