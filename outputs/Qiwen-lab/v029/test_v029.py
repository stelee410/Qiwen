import json
import unittest
from pathlib import Path

import numpy as np

from measure import read, sha
from prepare import DEV, FAMILY, select, signals
from recall import context_gate, decide
from score import evaluate, stats
from twins import build


class Tests(unittest.TestCase):
    def test_sources(self):
        c = ("甲", "一")
        self.assertEqual(decide(True, c, c, [1, 1]), "confirmed")
        for source in ("hearsay", "cloud", "local-copy", ""):
            self.assertEqual(decide(True, c, c, [1, 1], source), "unverified")
        for obs in [(None, "一"), ("甲", None), (None, None)]:
            self.assertEqual(context_gate(c, obs), "missing")
        self.assertEqual(context_gate(c, ("甲", "二")), "conflict")
        for votes in [None, [], [1], [0, 1], [-1, 2], [np.nan, 1], [np.inf, 1]]:
            self.assertEqual(decide(True, c, c, votes), "unsupported")
        self.assertEqual(decide(False, c, c, [5, 5]), "unfamiliar")

    def test_split(self):
        self.assertTrue(set(FAMILY[DEV]).isdisjoint(FAMILY[~DEV]))
        v, _, _, _, gold, _ = signals(Path("first"))
        settings = select(v, gold)
        gold[:, ~DEV] = -1
        for p, s in v.values():
            p[:, ~DEV] = 0
            s[:, ~DEV] = 100
        self.assertEqual(select(v, gold), settings)
        self.assertEqual(settings["chosen"]["hybrid"], "hybrid32")

    def test_replay(self):
        for f, d in read("first/evaluation.json").items():
            self.assertEqual(sha(f), d)
        rows = evaluate(Path("first"))
        self.assertEqual(json.loads(json.dumps(rows)), read("first/rows.json"))
        result = stats(rows)
        self.assertEqual(result, read("first/summary.json"))
        self.assertEqual(result["full"]["foil"]["old"]["error"], 132)
        for row in rows:
            self.assertTrue(
                all(
                    row["arms"][key] is None for key in ("partial", "empty", "external")
                )
            )
            if row["arms"]["final"] is not None:
                self.assertTrue(row["trace"]["familiar"])
                self.assertEqual(row["trace"]["ctx"], row["observed"])
                self.assertGreater(min(row["trace"]["margins"]), 0)
        self.assertFalse(result["passed"])

    def test_pairs(self):
        names, bank, queries, ctx, labels = build()
        self.assertEqual(len(names), 12)
        self.assertEqual(sorted(s for _, s in labels), list(range(24)))
        for i in range(0, 24, 2):
            self.assertEqual(ctx[i][0], ctx[i + 1][0])
            self.assertNotEqual(ctx[i], ctx[i + 1])
        self.assertTrue(set(bank).isdisjoint(queries))
        rows = read("extra/rows.json")
        self.assertEqual(len(rows), 96)
        for i in range(0, 96, 8):
            a, b = rows[i + 2], rows[i + 6]
            self.assertEqual(a["query"], b["query"])
            self.assertEqual(a["top"], b["top"])
            self.assertNotEqual(a["ctx"], b["ctx"])
            self.assertNotEqual(a["gold"], b["gold"])
        for x in rows:
            z = x["paths"]["main"]
            if z["out"] is not None:
                self.assertIn(z["out"], x["top"])
                self.assertGreater(sum(z["margins"]), 0)
                self.assertGreaterEqual(z["cos"], 0.54)
                self.assertEqual(ctx[z["out"]], tuple(x["ctx"]))

    def test_stage_effect(self):
        from stages import run

        t = run()
        self.assertEqual(t, read("stages.json"))
        self.assertEqual(t["early"]["both"], 5)
        self.assertEqual(t["late"]["both"], 0)
        self.assertEqual(t["ignore"]["swapped"]["error"], 24)

    def test_learned(self):
        from compare import report
        from learn import grade, train

        rows, summary = grade(Path("learned"))
        self.assertEqual(json.loads(json.dumps(rows)), read("learned/rows.json"))
        self.assertEqual(summary, read("learned/summary.json"))
        self.assertEqual(train(), read("learned/units.json"))
        self.assertEqual(report(), read("posthoc.json"))
        self.assertEqual(len(rows), 96)
        for x in rows:
            if x["pred"]["joint"] is not None:
                self.assertIn(x["event"], x["top"])
                self.assertGreaterEqual(x["trace"]["scores"]["joint"], 0.5)
        false = [
            x
            for x in rows
            if x["pred"]["joint"] is not None and x["pred"]["joint"] != x["gold"]
        ]
        self.assertEqual([x["title"] for x in false], ["观赛"])
        self.assertTrue(all(z < 0 for z in false[0]["trace"]["votes"]))


if __name__ == "__main__":
    unittest.main()
