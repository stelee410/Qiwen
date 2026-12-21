import unittest
from audit32 import timing, guard, analysis


class Audit(unittest.TestCase):
    def test_block_boundaries(self):
        # Adjacent prompts cannot share a measurement window.
        times = [[0.02] * 64 + [0.05] * 10, [0.05] * 64 + [0.02] * 55]
        rows = [dict(latency=v, ttft=1, decode={}) for v in times]
        r = timing(rows)
        self.assertEqual([r["windows"], r["above"]], [2, 1])
        self.assertAlmostEqual(r["slowest"], 20.0)
        self.assertAlmostEqual(r["tps"], 193 / sum(map(sum, times)))

    def test_sliding_tail(self):
        from audit_extra import rolling

        ts = [0.02] * 64 + [0.06] * 63
        r = rolling({"a": {"runs": [dict(latency=ts, name="q")]}}, ["a"])
        self.assertEqual((r["start"], r["count"]), (64, 64))
        self.assertAlmostEqual(r["lowest"], 64 / (0.02 + 63 * 0.06))

    def test_inclusive_guard(self):
        self.assertTrue(guard(8, True, 32, 32, 0.95))
        for args in [
            (8.001, True, 32, 32, 1),
            (7, False, 32, 32, 1),
            (7, True, 31, 32, 1),
            (7, True, 32, 32, 0.949),
        ]:
            self.assertFalse(guard(*args))

    def test_utility(self):
        r = analysis(
            dict(
                examples=8,
                loss=1,
                loss0=2,
                reads=4,
                reads0=3,
                hits=3,
                hits0=2,
                changed=3,
            )
        )
        self.assertEqual((r["net"], r["net0"], r["loss"]), (2, 1, 0.125))
