import unittest
from pathlib import Path
from report import validate, load, gate, swap


class Comparison(unittest.TestCase):
    def test_threshold(self):
        base = dict(valid=True, tps=20, p95_ms=80)
        good = dict(valid=True, tps=22, p95_ms=84, budget=8, rounds=2)
        self.assertTrue(gate(good, base))
        for field, value in dict(
            valid=False, tps=21.99, p95_ms=84.01, budget=12, rounds=1
        ).items():
            self.assertFalse(gate({**good, field: value}, base))

    def test_swap(self):
        self.assertEqual(swap("used = 1.50G"), swap("used = 1536.0M"))
        with self.assertRaises(ValueError):
            swap("unknown")

    def test_drift(self):
        folder = Path(__file__).with_name("run01")
        doc = load(folder / "uniform.json")
        ref = load(folder / "resident.json")

        def count():
            return validate(
                doc, "uniform", ref, False, {}, load("arc100.json")["rows"], None
            )

        self.assertEqual(count(), 404)
        doc["runs"][0]["ids"][0] += 1
        self.assertEqual(count(), 403)
        doc["counts"][0] += 1
        with self.assertRaises(ValueError):
            count()
        doc["counts"][0] -= 1
        doc["runs"][0]["prompt"][0] += 1
        with self.assertRaises(ValueError):
            count()
