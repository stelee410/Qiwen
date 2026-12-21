from unittest import TestCase
import numpy as np
from copy import deepcopy
from audit33 import metrics, inspect_policy, guard


class Scoring(TestCase):
    def test_boundaries(self):
        r = metrics(
            [
                dict(name="t", ttft=1.0, latency=ts, decode={})
                for ts in [[0.024] * 64 + [0.2] * 10, [0.03] * 64]
            ]
        )
        self.assertEqual((r["windows"], r["above"], r["rolling_n"]), (2, 1, 12))
        self.assertEqual(r["worst_start"], 11)
        self.assertAlmostEqual(r["rolling_min"], 64 / (0.024 * 54 + 2))

    def test_resource(self):
        self.assertTrue(guard(8, True, 6144, 6144, 0.95))
        self.assertFalse(guard(8.0001, True, 6144, 6144, 1))

    def test_trace(self):
        counts = [86] * 40
        table = np.zeros((40, 33))
        table[:, 0] = counts
        d = dict(policy_layers=table.tolist(), capacities=counts, events=[])
        for k in "received donated moves decisions reads promoted skipped hits steps joined_ns probes avoided_ns penalty_ns ghosts".split():
            d[k] = 0

        def run(v):
            inspect_policy(v, {}, dict(issued=0, join_ns=0), counts, "reward")

        run(d)
        for k in ("received", "steps", "decisions", "joined_ns"):
            with self.assertRaises(ValueError):
                run(dict(d, **{k: 3900}))
        r = deepcopy(d)
        r["policy_layers"][0][0] += 1
        with self.assertRaises(ValueError):
            run(r)

    def test_pairing_requires_identical_ids(self):
        from pairs import compare

        raw = {}
        for arm in ("old", "live"):
            for i in (1, 2):
                raw[arm + str(i)] = dict(
                    runs=[
                        dict(
                            name=n,
                            ids=[42] * 65,
                            latency=[0.04 if arm == "old" else 0.03] * 64,
                        )
                        for n in ("a", "b")
                    ]
                )
        self.assertEqual([p["both_faster"] for p in compare(raw)], [1, 1])
        raw["live1"]["runs"][0]["ids"][9] = 2
        self.assertEqual(compare(raw), [])
